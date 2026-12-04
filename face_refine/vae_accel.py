"""Scoped H3 encoder acceleration. Native blending, geometry and public VAE API.
No global monkey patches; unknown implementations always take the native route.
"""
from collections import OrderedDict
from contextlib import contextmanager
import hashlib
import inspect
import logging
import torch

LOG = logging.getLogger('H3 FaceRefine')


def tensor_digest(t):
    a = t.detach().to('cpu').contiguous()
    h = hashlib.sha256(str((tuple(a.shape), str(a.dtype))).encode())
    h.update(memoryview(a.reshape(-1).view(torch.uint8).numpy()).cast('B'))
    return h.hexdigest()


def h3_model(vae):
    m = getattr(vae, 'first_stage_model', None)
    if m is None or type(m).__name__ != 'MiniMaxH3VideoVAE' or type(m).__module__ != 'comfy.ldm.minimax.vae':
        return None
    return m


def native_model(vae):
    m = h3_model(vae)
    if m is None: return None
    if (getattr(m, 'clip_length', None), getattr(m, 'token_drop', None), getattr(m, 'vae_ratio_t', None), getattr(m, 'vae_ratio', None)) != (17,3,4,16):
        return None
    # Restrict to the inspected API and algorithm, not just a similarly named model.
    try:
        temporal = inspect.getsource(m.encode_temporal)
        spatial = inspect.getsource(m.tiled_encode)
        compact=''.join(temporal.split())
        if list(inspect.signature(m.encode_temporal).parameters)!=['x','device']:
            return None
        if not all(s in compact for s in ('i*self.clip_length:(i+1)*self.clip_length', 'self._adaptive_encode(self._normalize_pixels(clip_x))', 'torch.cat(z_list,dim=2)', 'z[:,:,:-self.token_drop]', 'pad_frames')):
            return None
        if not all(s in spatial for s in ('self.split_tiles', 'self._encode_moments', 'self.blend', 'latent_y_overlap', 'latent_x_overlap')):
            return None
        if any(n in vars(m) for n in ('tiled_encode', 'encode_temporal', '_encode_moments')):
            return None
    except (OSError, TypeError, AttributeError, ValueError):
        return None
    return m


def close_enough(a,b):
    # Conservative guard against a changed causal implementation or batch-dependent
    # behavior. Half/bfloat16 GPU convolution need not be bit-identical.
    if a.shape != b.shape: return False
    aa,bb=a.float(),b.float()
    delta=(aa-bb).abs()
    return bool(torch.isfinite(delta).all() and delta.max() <= .03125 and
                delta.square().mean().sqrt() <= .003 * bb.square().mean().sqrt().clamp_min(1.0))


@contextmanager
def temporary_methods(obj, **methods):
    old = {k: (k in vars(obj), vars(obj).get(k)) for k in methods}
    try:
        for k, fn in methods.items(): setattr(obj,k,fn)
        yield
    finally:
        for k,(present,value) in old.items():
            if present: setattr(obj,k,value)
            else: delattr(obj,k)


class EncoderSession:
    def __init__(self, vae, batch=2, trim=True, reuse=True, interrupt=lambda:None):
        self.model = native_model(vae)
        self.batch = max(1,int(batch)); self.trim=bool(trim); self.reuse=bool(reuse)
        self.interrupt=interrupt
        self.checked=set(); self.trim_checked=False
        self.blocks=OrderedDict(); self.block_bytes=0
        self.batch_calls=0; self.native_calls=0; self.trimmed=0; self.hits=0
        if self.model is None:
            LOG.info('FaceRefine VAE: unknown/native API; optimizations skipped')
        else:
            LOG.info('FaceRefine VAE: native H3 encoder; tile batch=%d, trim=%s, block reuse=%s',self.batch,self.trim,self.reuse)

    def _encode_group(self, encode, tiles):
        self.interrupt()
        if len(tiles)>self.batch and self.batch>1:
            out=[]; pos=0
            while pos<len(tiles):
                group=tiles[pos:pos+self.batch]
                out.extend(self._encode_group(encode,group)); pos+=len(group)
            return out
        if len(tiles)==1 or self.batch==1:
            self.native_calls+=len(tiles)
            return [encode(t) for t in tiles]
        key=(tuple(tiles[0].shape), str(tiles[0].dtype),len(tiles))
        # Only retry true CUDA OOM; never swallow illegal memory access/interrupts.
        oom=False; unsupported=False
        try:
            result=encode(torch.cat(tiles,dim=0)).split(tiles[0].shape[0],dim=0)
        except torch.cuda.OutOfMemoryError:
            oom=True
        except NotImplementedError:
            unsupported=True
        except RuntimeError as exc:
            # Some convolution backends reject batched geometry rather than OOM.
            # Never retry an illegal memory access or a generic kernel failure.
            message=str(exc).lower()
            if any(k in message for k in ('illegal memory', 'device-side assert', 'launch failure')) or not any(k in message for k in ('cudnn_status_not_supported','only supports batch size 1','batch size must be 1')):
                raise
            unsupported=True
        if unsupported:
            self.batch=1
            LOG.warning('FaceRefine VAE: backend rejected batched geometry; using individual tiles')
            return self._encode_group(encode,tiles)
        if oom:
            self.batch=max(1,self.batch//2)
            import comfy.model_management as mm
            mm.soft_empty_cache()
            LOG.warning('FaceRefine VAE: batch OOM; reducing tile batch to %d for this run',self.batch)
            return self._encode_group(encode,tiles)
        if len(result)!=len(tiles): raise RuntimeError('FaceRefine VAE: unexpected batch output')
        if key not in self.checked:
            # Validate the first tile for each geometry before accepting batched results.
            ref=encode(tiles[0]); self.native_calls+=1
            if not close_enough(result[0],ref):
                del result,ref
                self.batch=1
                LOG.warning('FaceRefine VAE: batched numerics outside tolerance; using native tile size')
                return self._encode_group(encode,tiles)
            self.checked.add(key)
            LOG.info('FaceRefine VAE: tile batch %d validated for %d frames',len(tiles),tiles[0].shape[2])
            del ref
        self.batch_calls+=1
        return list(result)

    def _can_batch(self,x):
        return x.is_cuda

    def _spatial(self,m,x,native_spatial,native_moments):
        # The original tiled_encode still performs all seam blending, in its exact
        # original order. Precompute only a few adjacent tiles on demand and feed
        # them to the native implementation. Match the views to avoid wrong order.
        yi,yl,_=m.split_tiles(x.shape[-2]); xi,xl,_=m.split_tiles(x.shape[-1])
        if self.batch==1 or not self._can_batch(x):
            self.native_calls+=len(yi)*len(xi)
            return native_spatial(x)
        views=[x[...,y:y+h,w:w+k] for y,h in zip(yi,yl) for w,k in zip(xi,xl)]
        pending=[]; cursor=0
        def provide(tile):
            nonlocal cursor,pending
            if cursor>=len(views) or tile.data_ptr()!=views[cursor].data_ptr() or tile.shape!=views[cursor].shape or tile.stride()!=views[cursor].stride():
                raise _UnexpectedTileOrder()
            if not pending:
                group=[views[cursor]]
                for v in views[cursor+1:cursor+self.batch]:
                    if v.shape!=group[0].shape: break
                    group.append(v)
                pending=self._encode_group(native_moments,group)
            cursor+=1
            return pending.pop(0)
        try:
            with temporary_methods(m,_encode_moments=provide):
                result=native_spatial(x)
            if cursor!=len(views) or pending: raise _UnexpectedTileOrder()
            return result
        except _UnexpectedTileOrder:
            self.batch=1
            pending.clear()
            LOG.warning('FaceRefine VAE: native tile traversal differs; using native encoder')
        return native_spatial(x)

    def _temporal(self,m,x,device,native_temporal):
        if x.ndim!=5 or x.shape[2]%17!=5:
            return native_temporal(x,device)
        parts=[]
        for start in range(0,x.shape[2],17):
            self.interrupt()
            raw=x[:,:,start:start+17]
            short=raw.shape[2]==5
            # No overlap-based guesses: only reuse byte-identical complete inputs.
            key=None
            if self.reuse and raw.device.type=='cpu':
                key=(tensor_digest(raw),str(device),self.batch,self.trim)
                cached=self.blocks.get(key)
                if cached is not None:
                    self.blocks.move_to_end(key); self.hits+=1
                    parts.append(cached.to(device)); continue
            clip=raw.to(device)
            def full():
                padded=torch.cat((clip,clip[:,:,-1:].expand(-1,-1,17-clip.shape[2],-1,-1)),dim=2) if short else clip
                result=m._adaptive_encode(m._normalize_pixels(padded))
                return result[:,:,:2].contiguous() if short else result
            if short and self.trim:
                result=m._adaptive_encode(m._normalize_pixels(clip))
                if not self.trim_checked:
                    ref=full()
                    if not close_enough(result,ref):
                        self.trim=False; result=ref
                        LOG.warning('FaceRefine VAE: short-tail numerics outside tolerance; retaining native padding')
                    self.trim_checked=True
                    if self.trim: LOG.info('FaceRefine VAE: short-tail equivalence check passed')
                    del ref
                else:
                    self.trimmed+=12
            else:
                result=full()
            # Do not publish under an earlier execution mode after a fallback.
            if key is not None:
                key=(key[0],str(device),self.batch,self.trim)
                cpu=result.detach().cpu().contiguous().clone()
                size=cpu.numel()*cpu.element_size()
                if size<=128<<20:
                    old=self.blocks.pop(key,None)
                    if old is not None: self.block_bytes-=old.numel()*old.element_size()
                    self.blocks[key]=cpu; self.block_bytes+=size
                    while self.block_bytes>128<<20:
                        _,old=self.blocks.popitem(last=False); self.block_bytes-=old.numel()*old.element_size()
            parts.append(result)
        return torch.cat(parts,dim=2)

    @contextmanager
    def patch(self):
        m=self.model
        if m is None or (self.batch==1 and not self.trim and not self.reuse):
            yield; return
        temporal=m.encode_temporal; spatial=m.tiled_encode; moments=m._encode_moments
        with temporary_methods(m,
                tiled_encode=lambda x:self._spatial(m,x,spatial,moments),
                encode_temporal=lambda x,device:self._temporal(m,x,device,temporal)):
            yield

    def finish(self):
        self.blocks.clear(); self.block_bytes=0
        LOG.info('FaceRefine VAE: batched calls=%d, individual calls=%d, short-tail padding frames avoided=%d, exact block hits=%d; effective batch=%d trim=%s',self.batch_calls,self.native_calls,self.trimmed,self.hits,self.batch,self.trim)


class _UnexpectedTileOrder(Exception):
    pass
