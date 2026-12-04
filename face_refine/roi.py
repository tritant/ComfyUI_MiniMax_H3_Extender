"""Local inverse affine compositing. Same mask, feather and per-frame weighting."""
import math
import numpy as np
import torch
import torch.nn.functional as F
from .core import _face_region_mask


def merge_atlas_roi(original, corrected, atlas, transform, blend, colour_match):
    import comfy.model_management as mm
    dev = mm.get_torch_device()
    valid = int(transform['valid_frames']); cell = int(transform['atlas_cell'])
    W,H = transform['src_size']
    # Full-frame normalized coordinates are tiny 1-D vectors; use the same
    # align_corners=False convention as affine_grid, but only sample the ROI.
    xs = torch.linspace(-1,1,W,device=dev,dtype=torch.float32)*((W-1)/W)
    ys = torch.linspace(-1,1,H,device=dev,dtype=torch.float32)*((H-1)/H)
    for record in transform['multi_face_tracks']:
        ox,oy = record['origin']
        indices = [i for i in range(valid) if record['weights'][i]>0]
        # Preserve original pairs, because feather is based on the first crop of each pair.
        for start in range(0,len(indices),2):
            mm.throw_exception_if_processing_interrupted()
            ids=indices[start:start+2]
            feather=max(1,min(int(round(6*cell/max(float(record['boxes'][ids[0]][3]),1))),cell//3))
            for i in ids:
                x,y,bw,bh=map(float,record['boxes'][i])
                # grid_sample zero padding extends at most half a canvas pixel outside crop.
                x0=max(0,math.floor(x-bw/cell-1)); x1=min(W,math.ceil(x+bw+bw/cell+1))
                y0=max(0,math.floor(y-bh/cell-1)); y1=min(H,math.ceil(y+bh+bh/cell+1))
                if x0>=x1 or y0>=y1: continue
                gx=xs[x0:x1]*(W/bw)+((W-2*x)/bw-1)
                gy=ys[y0:y1]*(H/bh)+((H-2*y)/bh-1)
                yy,xx=torch.meshgrid(gy,gx,indexing='ij')
                grid=torch.stack((xx,yy),-1).unsqueeze(0)
                mask=_face_region_mask(cell,cell,record['face_rect'][i],12,feather,'rect',dev,torch.float32)
                crop=atlas[i:i+1,oy:oy+cell,ox:ox+cell,:3].to(dev).movedim(-1,1).float()
                patch=F.grid_sample(crop,grid,mode='bilinear',padding_mode='zeros',align_corners=False).movedim(1,-1)
                m=F.grid_sample(mask,grid,mode='bilinear',padding_mode='zeros',align_corners=False).clamp(0,1).movedim(1,-1)
                source=transform['source'][i]
                base=torch.from_numpy(np.array(original[source,y0:y1,x0:x1],copy=True)).to(dev).float().div_(255).unsqueeze(0)
                if colour_match>0:
                    wsum=m.sum((1,2),keepdim=True).clamp_min(1e-6)
                    bmu=(base*m).sum((1,2),keepdim=True)/wsum; pmu=(patch*m).sum((1,2),keepdim=True)/wsum
                    bsd=(((base-bmu)**2*m).sum((1,2),keepdim=True)/wsum).sqrt().clamp_min(1e-6)
                    psd=(((patch-pmu)**2*m).sum((1,2),keepdim=True)/wsum).sqrt().clamp_min(1e-6)
                    adj=(patch-pmu)*(bsd/psd)+bmu
                    patch=(patch+(adj-patch)*float(colour_match)).clamp(0,1)
                m=m*(float(blend)*float(record['weights'][i]))
                patch=((1-m)*base+m*patch).cpu()
                base=base.cpu()
                existing=torch.from_numpy(np.array(corrected[source,y0:y1,x0:x1],copy=True)).float().div_(255).unsqueeze(0)
                corrected[source,y0:y1,x0:x1]=((existing+patch-base).clamp_(0,1)*255).round().to(torch.uint8).numpy()[0]
