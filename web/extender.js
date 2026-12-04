import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const TARGET = "MiniMaxH3Extender";
const FINAL_TARGET = "MiniMaxH3MotionContextDiskFinalDecode";
const PROGRESS_EVENT = "h3_extender_progress";
const PROMPT_PACK_EVENT = "h3_extender_prompt_pack_import";
const REF_PACK_EVENT = "h3_extender_ref_pack_import";
const CARD_WIDTH = 318;
const UI_MIN_HEIGHT = 650;
const NODES2_MIN_HEIGHT = 700;
// Keep a real visual gap between the native Nodes 2.0 widgets and the CLIP
// panel. This is internal padding only: we deliberately do NOT rewrite Vue
// grid tracks or absolutely position the DOM widget.
const NODES2_TOP_GAP = 28;
const NODE_MIN_WIDTH = 520;
const BOTTOM_PAD = 16;
// Leave an empty gutter under each card so an overlay horizontal scrollbar
// never covers the Validated/footer row.
const CARD_SCROLLBAR_SPACE = 24;
// Cards keep the same compact structure in both modes. FL2VA keyframes live
// in the shared media strip above the cards; FL2VA also exposes one compact
// per-card dynamic image guides with exact frame indices.
const CARD_MIN_HEIGHT_REF2VA = 455;
const CARD_MIN_HEIGHT_FL2VA = 560;
const REF_SLOT_WIDTH = 96;
const FL2VA_FRAME_SLOT_WIDTH = 145;
const REF_THUMB_HEIGHT = 96;
// Reserve the scrollbar inside the existing reference section only.
// Do not grow the DOM widget or alter card sizing/layout for this.
const REF_SCROLLBAR_SPACE = 14;
const REF_SECTION_HEIGHT = 160;
const MAX_IMAGE_REFS = 9;
const MAX_MIXED_REFS = 12;
const MAX_FL2VA_GUIDES = 3;
const MAX_RESOLUTION = 4096;
const DEFAULT_MEGAPIXELS = 0.40;

// Nodes 2.0 lifecycle guard. Workflow loading is bracketed by the official
// beforeConfigureGraph/afterConfigureGraph extension hooks; while this flag is
// set, custom DOM code may render but must not publish graph mutations or
// restore cache state from temporary schema defaults.
let h3GraphConfiguring = false;

function isH3GraphConfiguring() {
    return h3GraphConfiguring;
}

function maxSelectedLoraRows(state) {
    let maxRows = 0;
    for (const clip of state?.clips || []) {
        const rows = Array.isArray(clip?.loras)
            ? clip.loras.filter((cfg) => String(cfg?.name || "").trim()).length
            : (String(clip?.lora?.name || "").trim() ? 1 : 0);
        maxRows = Math.max(maxRows, rows);
    }
    return maxRows;
}

function cardMinHeightForState(state) {
    const fl2va = String(state?.generation_mode || "ref2va") === "fl2va";
    const base = fl2va ? CARD_MIN_HEIGHT_FL2VA : CARD_MIN_HEIGHT_REF2VA;
    // One empty Add-LoRA selector is already included in the base height.
    // Each selected LoRA adds one full row above it.
    return base + maxSelectedLoraRows(state) * 46;
}

function uiMinHeightForState(state) {
    // Both modes own the same media strip above the cards: Ref2VA shows the
    // nine internal references, FL2VA shows each plan's First/Last frames.
    // Keeping one fixed strip height also prevents mode switches from pulling
    // the DOM widget upward into the native widgets in Nodes 2.0.
    const refineExtra = state?.refine_enabled ? 66 : 0;
    return Math.max(UI_MIN_HEIGHT, 55 + refineExtra + REF_SECTION_HEIGHT + cardMinHeightForState(state) + CARD_SCROLLBAR_SPACE);
}

function nodes2MinHeightForState(state) {
    return Math.max(NODES2_MIN_HEIGHT, uiMinHeightForState(state) + NODES2_TOP_GAP);
}

const PROJECT_WIDGETS = [
    "run_mode",
    "width",
    "height",
    "ref_image_size",
    "steps",
    "sampler_name",
    "scheduler",
    "denoise",
    "context_length",
    "audio_context_length",
    "clips_json",
    "resolution_mode",
    "megapixels",
    "refs_json",
    "generation_mode",
    "motion_context",
    "refine_enabled",
    "refine_scale",
    "refine_steps",
    "refine_denoise",
];

const FINAL_PROJECT_WIDGETS = [
    "filename_prefix",
    "output_directory",
    "codec",
    "crf",
    "preset",
    "audio_bitrate",
    "auto_save_project",
    "save_individual_clips",
    "relayvsr_x2",
    "relayvsr_detail",
    "face_refine_enabled",
    "face_refine_settings",
];

function boolValue(value, defaultValue = true) {
    if (value === undefined || value === null || value === "") return Boolean(defaultValue);
    if (value === false || value === 0) return false;
    const text = String(value).trim().toLowerCase();
    if (["false", "0", "off", "no"].includes(text)) return false;
    if (["true", "1", "on", "yes"].includes(text)) return true;
    return Boolean(value);
}

function refineSettingsOpenFromNode(node) {
    return boolValue(node?.properties?.h3_refine_settings_open, false);
}

function persistRefineSettingsOpen(node, runtime, open) {
    const next = Boolean(open);
    if (runtime) runtime.refineSettingsOpen = next;
    if (!node.properties || typeof node.properties !== "object") node.properties = {};
    node.properties.h3_refine_settings_open = next;
    notifyWorkflowChanged(node, runtime);
    captureNativeWorkflowState(node, runtime);
}

function ref2vaIndependentMode(state) {
    return String(state?.generation_mode || "ref2va") === "ref2va" && state?.motion_context === false;
}

function randomAccessMode(state) {
    return String(state?.generation_mode || "ref2va") === "fl2va" || ref2vaIndependentMode(state);
}

function clipHasPhysicalCache(runtime, clip, index) {
    if (randomAccessMode(runtime?.state)) {
        return runtime?.cachedClipIds?.has(String(clip?.id || "")) || false;
    }
    return Number(index) >= 0 && Number(index) < Number(runtime?.cachedCount || 0);
}

function validationStateKey(modeOrState = "ref2va", motionContext = null) {
    const stateLike = modeOrState && typeof modeOrState === "object" ? modeOrState : null;
    const mode = String(stateLike?.generation_mode ?? modeOrState ?? "ref2va") === "fl2va" ? "fl2va" : "ref2va";
    if (mode === "fl2va") return "fl2va";
    const motion = stateLike ? stateLike.motion_context !== false : boolValue(motionContext, true);
    return motion ? "ref2va_motion" : "ref2va_independent";
}

// Validation and reference semantics are user-controlled. The Extender never
// associates Ref N with Clip N and never decides which clip a reference edit
// invalidates. Existing validation flags stay exactly as the user left them.
// The one unavoidable global exception is RESOLUTION: cached latents cannot be
// reused at another geometry, so an effective width/height change immediately
// clears validation for the whole chain.


function emptyRefsState() {
    return { version: 2, refs: Array(MAX_IMAGE_REFS).fill(null) };
}

function normalizeRefDescriptor(value) {
    if (!value || typeof value !== "object") return null;
    const id = String(value.id || value.ref_id || "").toLowerCase();
    if (!/^[0-9a-f]{64}$/.test(id)) return null;
    const sourceCandidate = String(value.source_id || value.original_id || id).toLowerCase();
    const source_id = /^[0-9a-f]{64}$/.test(sourceCandidate) ? sourceCandidate : id;
    const adjustment = (name) => {
        const n = Number(value[name] ?? 100);
        return Number.isFinite(n) ? Math.min(200, Math.max(0, n)) : 100;
    };
    const descriptor = {
        id,
        source_id,
        original_name: String(value.original_name || value.name || "reference.png"),
        width: Math.max(0, Number(value.width || 0)),
        height: Math.max(0, Number(value.height || 0)),
        size_bytes: Math.max(0, Number(value.size_bytes || 0)),
        saturation: adjustment("saturation"),
        contrast: adjustment("contrast"),
        brightness: adjustment("brightness"),
    };
    const externalSignature = String(value.external_signature || "").toLowerCase();
    if (/^[0-9a-f]{64}$/.test(externalSignature)) {
        descriptor.external_signature = externalSignature;
    }
    return descriptor;
}

function normalizeMediaDescriptor(value, expectedKind = "") {
    if (!value || typeof value !== "object") return null;
    const id = String(value.id || value.media_id || "").toLowerCase();
    if (!/^[0-9a-f]{64}$/.test(id)) return null;
    const kind = String(expectedKind || value.kind || "").toLowerCase();
    if (!["video", "audio"].includes(kind)) return null;
    return {
        id,
        kind,
        original_name: String(value.original_name || value.name || `local_ref.${kind}`),
        size_bytes: Math.max(0, Number(value.size_bytes || 0)),
        duration: Math.max(0, Number(value.duration || 0)),
        width: Math.max(0, Number(value.width || 0)),
        height: Math.max(0, Number(value.height || 0)),
        fps: Math.max(0, Number(value.fps || 0)),
        frame_count: Math.max(0, Math.trunc(Number(value.frame_count || 0))),
        has_audio: Boolean(value.has_audio),
        video_codec: String(value.video_codec || ""),
        audio_codec: String(value.audio_codec || ""),
    };
}

function continueVideoDescriptor(state) {
    return normalizeMediaDescriptor(state?.continue_existing_video, "video");
}

function activeContinueVideoDescriptor(runtime) {
    return normalizeMediaDescriptor(runtime?.continueVideoPreviewMeta, "video")
        || continueVideoDescriptor(runtime?.state);
}

function applyExecutedContinueVideoDescriptor(runtime, info) {
    if (!runtime?.state || !info || typeof info !== "object") return null;
    const source = normalizeMediaDescriptor(info.continue_existing_video, "video")
        || normalizeMediaDescriptor(info.source_video_normalized, "video");
    if (!source) return null;
    runtime.state.continue_existing_video = source;
    runtime.continueVideoPreviewMeta = source;
    runtime.continueVideoWorkingMeta = normalizeMediaDescriptor(info.source_video_normalized, "video");
    if (info.continue_video_resize && typeof info.continue_video_resize === "object") {
        runtime.state.continue_video_resize = normalizedContinueVideoResize(info.continue_video_resize);
    }
    return source;
}

function localMediaPreviewUrl(value) {
    const media = normalizeMediaDescriptor(value);
    if (!media) return "";
    const base = api.apiURL(`/h3_extender/local_media/${media.id}`);
    const params = new URLSearchParams();
    params.set("kind", media.kind);
    // The original name is never displayed in the UI; it is used only so the
    // backend can return the correct MIME type for the browser player.
    if (media.original_name) params.set("name", media.original_name);
    return `${base}?${params.toString()}`;
}

function emptyLocalRefs() {
    return { version: 1, images: [], videos: [], audios: [] };
}

function normalizeLocalRefs(value) {
    const raw = value && typeof value === "object" ? value : {};
    const out = emptyLocalRefs();
    const normalizeRows = (key, limit, kind = "") => {
        const seen = new Set();
        const rows = Array.isArray(raw[key]) ? raw[key] : [];
        for (const item of rows.slice(0, limit)) {
            const slot = Math.trunc(Number(item?.slot || 0));
            if (!(slot >= 1 && slot <= limit) || seen.has(slot)) continue;
            if (key === "images") {
                const ref = normalizeRefDescriptor(item?.ref || item?.image);
                if (!ref) continue;
                out.images.push({ slot, ref });
            } else {
                const media = normalizeMediaDescriptor(item?.media || item, kind);
                if (!media) continue;
                out[key].push({ slot, media });
            }
            seen.add(slot);
        }
        out[key].sort((a, b) => a.slot - b.slot);
    };
    normalizeRows("images", MAX_IMAGE_REFS);
    normalizeRows("videos", MAX_VIDEO_REFS, "video");
    normalizeRows("audios", MAX_STANDALONE_AUDIO_REFS, "audio");
    return out;
}

function localRefCount(clip) {
    const local = normalizeLocalRefs(clip?.local_refs);
    return local.images.length + local.videos.length + local.audios.length;
}

function normalizeRefsArray(values) {
    // Ref slots are stable logical identities. Never compact holes: moving Ref 3
    // into Ref 2 would silently break prompts that intentionally use <Picture 3>.
    const refs = Array(MAX_IMAGE_REFS).fill(null);
    const source = Array.isArray(values) ? values : [];
    for (let i = 0; i < Math.min(MAX_IMAGE_REFS, source.length); i++) {
        refs[i] = normalizeRefDescriptor(source[i]);
    }
    return refs;
}

function parseRefsState(raw) {
    try {
        const parsed = typeof raw === "string" ? JSON.parse(raw || "{}") : raw;
        const refs = Array.isArray(parsed) ? parsed : parsed?.refs;
        return { version: 2, refs: normalizeRefsArray(Array.isArray(refs) ? refs : []) };
    } catch (_) {
        return emptyRefsState();
    }
}

function serializeRefsState(state) {
    return JSON.stringify({ version: 2, refs: normalizeRefsArray(state?.refs || []) });
}

function refCount(runtime) {
    return (runtime?.refsState?.refs || []).filter(Boolean).length;
}

function refImageUrl(ref) {
    if (!ref?.id) return "";
    return api.apiURL("/h3_extender/ref/image?id=" + encodeURIComponent(String(ref.id)));
}

function sameRefContent(a, b) {
    return String(a?.id || "") === String(b?.id || "");
}

function removeLegacyImageRefInputs(node) {
    if (!node?.inputs) return false;
    let removed = false;
    for (let index = node.inputs.length - 1; index >= 0; index--) {
        const name = String(node.inputs[index]?.name || "");
        if (/^ref_[1-9]$/.test(name)) {
            try {
                node.removeInput(index);
                removed = true;
            } catch (_) {}
        }
    }
    if (removed) node.graph?.setDirtyCanvas(true, true);
    return removed;
}


const MAX_VIDEO_REFS = 3;
const MAX_STANDALONE_AUDIO_REFS = 3;
const REF_VIDEO_RE = /^ref_video_([1-3])$/;
const REF_VIDEO_AUDIO_RE = /^ref_video_audio_([1-3])$/;
const REF_VIDEO_FPS_RE = /^ref_video_fps_([1-3])$/;
const REF_AUDIO_RE = /^ref_audio_([1-3])$/;

function inputConnected(input) {
    return input?.link !== null && input?.link !== undefined;
}

function findInputEntry(node, name) {
    const inputs = node?.inputs || [];
    for (let slot = 0; slot < inputs.length; slot++) {
        if (String(inputs[slot]?.name || "") === String(name)) {
            return { input: inputs[slot], slot };
        }
    }
    return null;
}

function projectContinueVideoDescriptor(projectPayload) {
    const extender = projectPayload?.extender || {};
    const settings = extender?.settings || {};
    const raw = String(extender?.clips_json || settings?.clips_json || "");
    if (!raw.trim()) return null;
    return continueVideoDescriptor(parseState(raw));
}

function disconnectContinueVideoForProjectLoad(node, runtime) {
    const entry = findInputEntry(node, "continue_existing_video");
    if (!entry || !inputConnected(entry.input)) return false;

    // A portable project's embedded Clip 0 is authoritative. Detach any old
    // workflow VIDEO cable before hydrating the imported state so the next
    // Queue cannot silently replace the restored source with the previously
    // connected Load Video. Suppress the ordinary disconnect invalidation: the
    // backend has just installed the imported project's cache and Clip 0.
    runtime.suppressContinueVideoDisconnectClear = true;
    runtime.continueVideoProbeEpoch = Number(runtime.continueVideoProbeEpoch || 0) + 1;
    runtime.continueVideoProbeBusy = false;
    runtime.continueVideoProbeKey = "";

    let disconnected = false;
    try {
        if (typeof node.disconnectInput === "function") {
            node.disconnectInput(entry.slot);
            disconnected = !inputConnected(entry.input);
        }
        if (!disconnected && typeof node.graph?.removeLink === "function") {
            const linkId = entry.input?.link;
            if (linkId !== null && linkId !== undefined) node.graph.removeLink(linkId);
            disconnected = !inputConnected(entry.input);
        }
    } catch (error) {
        console.warn("[MiniMax H3 Extender] Failed to detach continue_existing_video while loading project", error);
    }

    if (!disconnected) {
        runtime.suppressContinueVideoDisconnectClear = false;
        return false;
    }

    runtime.continueVideoSocketConnected = false;
    // onConnectionsChange defers refreshContinueVideoSocketState() with a zero
    // timeout. Keep the guard alive long enough for that callback, but never let
    // a missed callback suppress a later real user disconnect.
    setTimeout(() => {
        runtime.suppressContinueVideoDisconnectClear = false;
    }, 100);
    return true;
}

function addDynamicRefInput(node, name, type, tooltip = "") {
    if (!node || findInputEntry(node, name)) return false;
    try {
        const input = node.addInput(name, type, tooltip ? { tooltip } : undefined);
        // LiteGraph versions differ on whether addInput returns the slot object.
        // If it does, keep the tooltip there too; otherwise the socket still works.
        if (input && tooltip && !input.tooltip) input.tooltip = tooltip;
        return true;
    } catch (_) {
        return false;
    }
}

function removeDynamicRefInput(node, name, linkSnapshot = null) {
    const entry = findInputEntry(node, name);
    if (!entry || inputConnectedDuringSync(linkSnapshot, entry.input)) return false;
    try {
        node.removeInput(entry.slot);
        return true;
    } catch (_) {
        return false;
    }
}

function globalReferenceOccupancy(node, runtime) {
    const pictures = new Set();
    const videos = new Set();
    const audios = new Set();
    (runtime?.refsState?.refs || []).forEach((ref, index) => {
        if (ref) pictures.add(index + 1);
    });
    for (let slot = 1; slot <= MAX_VIDEO_REFS; slot++) {
        if (
            inputConnected(findInputEntry(node, `ref_video_${slot}`)?.input)
            || inputConnected(findInputEntry(node, `ref_video_fps_${slot}`)?.input)
            || inputConnected(findInputEntry(node, `ref_video_audio_${slot}`)?.input)
        ) videos.add(slot);
    }
    let numberedAudioConnected = false;
    for (let slot = 1; slot <= MAX_STANDALONE_AUDIO_REFS; slot++) {
        if (inputConnected(findInputEntry(node, `ref_audio_${slot}`)?.input)) {
            audios.add(slot);
            numberedAudioConnected = true;
        }
    }
    if (!numberedAudioConnected && inputConnected(findInputEntry(node, "ref_audio")?.input)) {
        audios.add(1);
    }
    return { pictures, videos, audios };
}

function usedLocalSlots(clip, kind) {
    const local = normalizeLocalRefs(clip?.local_refs);
    const key = kind === "picture" ? "images" : (kind === "video" ? "videos" : "audios");
    return new Set((local[key] || []).map((item) => Number(item.slot)));
}

function localSlotReservations(runtime, kind) {
    // Local slot numbers are clip-local identities, so different clips may reuse
    // the same logical number. A GLOBAL slot, however, must stay unavailable as
    // long as at least one clip owns that number locally; otherwise adding a new
    // global later would silently collide with an existing clip-local tag.
    const reserved = new Set();
    for (const clip of runtime?.state?.clips || []) {
        for (const slot of usedLocalSlots(clip, kind)) reserved.add(Number(slot));
    }
    return reserved;
}

function firstFreeLocalSlot(node, runtime, clip, kind) {
    const occupied = globalReferenceOccupancy(node, runtime);
    const globalSet = kind === "picture" ? occupied.pictures : (kind === "video" ? occupied.videos : occupied.audios);
    const localSet = usedLocalSlots(clip, kind);
    const limit = kind === "picture" ? MAX_IMAGE_REFS : (kind === "video" ? MAX_VIDEO_REFS : MAX_STANDALONE_AUDIO_REFS);
    for (let slot = 1; slot <= limit; slot++) {
        if (!globalSet.has(slot) && !localSet.has(slot)) return slot;
    }
    return null;
}

function localRefsConflictSummary(node, runtime, clip) {
    const occupied = globalReferenceOccupancy(node, runtime);
    const local = normalizeLocalRefs(clip?.local_refs);
    const conflicts = [];
    for (const item of local.images) if (occupied.pictures.has(item.slot)) conflicts.push(`Picture ${item.slot}`);
    for (const item of local.videos) if (occupied.videos.has(item.slot)) conflicts.push(`Video ${item.slot}`);
    for (const item of local.audios) if (occupied.audios.has(item.slot)) conflicts.push(`Audio ${item.slot}`);
    return conflicts;
}

async function persistLocalRefInvalidation(node, runtime, clipIndex, validatedState = false) {
    const index = Number(clipIndex);
    if (!Number.isInteger(index) || index < 0) return false;
    const generationMode = String(runtime?.state?.generation_mode || "ref2va") === "fl2va" ? "fl2va" : "ref2va";
    const fl2vaDependentClipIds = (generationMode === "fl2va" && !Boolean(validatedState))
        ? fl2vaPreviousDependentIndices(runtime?.state, index)
            .map((depIndex) => String(runtime?.state?.clips?.[depIndex]?.id || ""))
            .filter(Boolean)
        : [];
    try {
        const response = await fetch(api.apiURL("/h3_extender/local_ref_invalidate"), {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                owner_id: String(node?.id ?? ""),
                generation_mode: generationMode,
                motion_context: runtime?.state?.motion_context !== false,
                clip_index: index,
                clip_id: String(runtime?.state?.clips?.[index]?.id || ""),
                validated: Boolean(validatedState),
                dependent_clip_ids: fl2vaDependentClipIds,
            }),
        });
        const payload = await response.json().catch(() => ({}));
        if (!response.ok || !payload?.ok) {
            throw new Error(payload?.error || `Local reference invalidation failed (${response.status}).`);
        }
        return true;
    } catch (error) {
        runtime.statusText = `Local reference invalidation failed: ${String(error?.message || error)}`;
        alert(runtime.statusText);
        return false;
    }
}

async function prepareLocalRefMutation(node, runtime, clipIndex) {
    const index = Number(clipIndex);
    if (!Number.isInteger(index) || index < 0) return false;
    const clip = runtime?.state?.clips?.[index];
    const isComputed = randomAccessMode(runtime?.state)
        ? runtime?.computedClipIds?.has(String(clip?.id || ""))
        : runtime?.computedIndices?.has(index);
    if (isComputed) {
        const ok = await discardComputedClip(node, runtime, index);
        if (!ok) return false;
    }
    if (randomAccessMode(runtime?.state)) {
        const wasValidated = Boolean(clip?.validated);
        if (clip) clip.validated = false;
        runtime?.validatedClipIds?.delete(String(clip?.id || ""));
        if (wasValidated) runtime.validatedCount = Math.max(0, Number(runtime?.validatedCount || 0) - 1);
    } else {
        invalidateFrom(runtime.state, index);
    }

    // A future Ref2VA Motion-Context card may legitimately have local refs
    // before it has ever been generated. In that case there is no disk segment
    // to invalidate, so do not send an out-of-range clip_index to the manifest
    // route. The new local ref will simply be part of that clip's first render.
    if (!clipHasPhysicalCache(runtime, clip, index)) return true;

    if (!(await persistLocalRefInvalidation(node, runtime, index))) return false;
    return true;
}

function graphLinkById(graph, linkId) {
    if (!graph || linkId === null || linkId === undefined) return null;
    try {
        if (graph.links instanceof Map) return graph.links.get(linkId) || null;
        if (graph.links && graph.links[linkId] !== undefined) return graph.links[linkId];
        if (graph._links instanceof Map) return graph._links.get(linkId) || null;
        if (graph._links && graph._links[linkId] !== undefined) return graph._links[linkId];
    } catch (_) {}
    return null;
}

function graphIncomingLinksBySlot(node) {
    const result = new Map();
    const graph = node?.graph;
    if (!graph || node?.id === null || node?.id === undefined) return result;
    const seen = new Set();
    const collect = (store) => {
        if (!store) return;
        let values = [];
        try {
            if (store instanceof Map) values = Array.from(store.values());
            else if (Array.isArray(store)) values = store;
            else if (typeof store === "object") values = Object.values(store);
        } catch (_) {
            return;
        }
        for (const link of values) {
            if (!link || seen.has(link)) continue;
            seen.add(link);
            if (String(link.target_id) !== String(node.id)) continue;
            const slot = Number(link.target_slot);
            if (Number.isInteger(slot)) result.set(slot, link);
        }
    };
    collect(graph.links);
    collect(graph._links);
    return result;
}

function inputLinkAtSlot(node, slot, graphLinksBySlot = null) {
    if (!node || !Number.isInteger(Number(slot))) return null;
    const index = Number(slot);

    // Prefer ComfyUI/LiteGraph's slot API while the original socket order is
    // still intact. Some frontends expose input.link only as a view derived from
    // the input's current numeric position, so reading it after a reorder is too
    // late to identify the cable that belonged to the socket.
    if (typeof node.getInputLink === "function") {
        try {
            const resolved = node.getInputLink(index);
            const link = (resolved && typeof resolved === "object")
                ? resolved
                : graphLinkById(node.graph, resolved);
            if (link && String(link.target_id) === String(node.id)) return link;
        } catch (_) {}
    }

    const bySlot = graphLinksBySlot || graphIncomingLinksBySlot(node);
    const stored = bySlot.get(index) || null;
    if (stored && String(stored.target_id) === String(node.id)) return stored;

    // Very old LiteGraph fallback where each input owns a concrete link id.
    const input = node.inputs?.[index];
    const legacy = graphLinkById(node.graph, input?.link);
    if (legacy && String(legacy.target_id) === String(node.id)) return legacy;
    return null;
}

function snapshotIncomingInputLinks(node) {
    const records = [];
    const connectedInputs = new Set();
    if (!node?.inputs?.length) return { records, connectedInputs };

    const graphLinksBySlot = graphIncomingLinksBySlot(node);
    const seenLinks = new Set();
    for (let slot = 0; slot < node.inputs.length; slot++) {
        const input = node.inputs[slot];
        const link = inputLinkAtSlot(node, slot, graphLinksBySlot);
        if (!link || seenLinks.has(link)) continue;
        seenLinks.add(link);
        connectedInputs.add(input);
        records.push({
            input,
            name: String(input?.name || ""),
            link,
            originalSlot: slot,
        });
    }
    return { records, connectedInputs };
}

function inputConnectedDuringSync(snapshot, input) {
    return Boolean(snapshot?.connectedInputs?.has(input) || inputConnected(input));
}

function restoreIncomingInputLinks(node, snapshot) {
    if (!node?.inputs?.length || !snapshot?.records?.length) return;

    const slotByInput = new Map();
    const slotByName = new Map();
    node.inputs.forEach((input, slot) => {
        slotByInput.set(input, slot);
        const name = String(input?.name || "");
        if (name && !slotByName.has(name)) slotByName.set(name, slot);
    });

    const moves = [];
    for (const record of snapshot.records) {
        const slot = slotByInput.has(record.input)
            ? slotByInput.get(record.input)
            : slotByName.get(record.name);
        if (!Number.isInteger(slot)) continue;
        const link = record.link;
        if (!link || String(link.target_id) !== String(node.id)) continue;
        if (Number(link.target_slot) !== slot) moves.push({ link, slot, name: record.name });
    }
    if (!moves.length) return;

    // Temporarily vacate every moving destination before placing the links on
    // their final sockets. This avoids slot collisions when two connected inputs
    // exchange positions in frontends that validate target-slot ownership.
    const incoming = graphIncomingLinksBySlot(node);
    let highestSlot = node.inputs.length;
    for (const slot of incoming.keys()) highestSlot = Math.max(highestSlot, Number(slot) || 0);
    for (const { link } of moves) highestSlot = Math.max(highestSlot, Number(link.target_slot) || 0);
    const parkBase = highestSlot + node.inputs.length + 1024;

    try {
        moves.forEach(({ link }, index) => {
            link.target_slot = parkBase + index;
        });
        for (const { link, slot } of moves) link.target_slot = slot;
    } catch (error) {
        // Legacy LiteGraph uses plain numeric target_slot values; newer stores may
        // expose validating setters. Always make one best-effort final placement
        // before reporting the failure so a temporary parking slot cannot persist.
        for (const { link, slot } of moves) {
            try { link.target_slot = slot; } catch (_) {}
        }
        console.warn("[MiniMax H3 Extender] Failed to fully restore input links after socket reorder", error);
    }

    for (const { link, slot, name } of moves) {
        if (Number(link.target_slot) !== slot) {
            console.warn(
                `[MiniMax H3 Extender] Input link restore mismatch for ${name || `slot ${slot}`}: expected ${slot}, got ${String(link.target_slot)}`
            );
        }
    }
}

function normalizeDynamicReferenceInputOrder(node, linkSnapshot = null) {
    // addInput() always appends sockets, so an autogrown ref_audio_3 could end up
    // below the already-visible video sockets. Rebuild only the visual socket
    // order after each sync while preserving the exact input objects and cables.
    // Desired order:
    //   static model inputs (except trailing sigmas)
    //   ref_audio_1..3
    //   ref_video_1 / fps_1 / video_audio_1
    //   ref_video_2 / fps_2 / video_audio_2
    //   ref_video_3 / fps_3 / video_audio_3
    //   ref_pack / prompt_pack
    //   sigmas
    //   continue_existing_video (v2.9.0 append-only socket; always last)
    if (!node?.inputs?.length) return false;

    const packOrder = ["ref_pack", "prompt_pack"];
    const trailingOrder = ["sigmas", "continue_existing_video"];
    const dynamicNames = new Set([...packOrder, ...trailingOrder]);
    for (let i = 1; i <= MAX_STANDALONE_AUDIO_REFS; i++) {
        dynamicNames.add(`ref_audio_${i}`);
    }
    for (let i = 1; i <= MAX_VIDEO_REFS; i++) {
        dynamicNames.add(`ref_video_${i}`);
        dynamicNames.add(`ref_video_fps_${i}`);
        dynamicNames.add(`ref_video_audio_${i}`);
    }

    const byName = new Map();
    const staticInputs = [];
    for (const input of node.inputs) {
        const name = String(input?.name || "");
        if (dynamicNames.has(name)) byName.set(name, input);
        else staticInputs.push(input);
    }

    const desired = [...staticInputs];
    for (let i = 1; i <= MAX_STANDALONE_AUDIO_REFS; i++) {
        const input = byName.get(`ref_audio_${i}`);
        if (input) desired.push(input);
    }
    for (let i = 1; i <= MAX_VIDEO_REFS; i++) {
        for (const name of [
            `ref_video_${i}`,
            `ref_video_fps_${i}`,
            `ref_video_audio_${i}`,
        ]) {
            const input = byName.get(name);
            if (input) desired.push(input);
        }
    }
    for (const name of packOrder) {
        const input = byName.get(name);
        if (input) desired.push(input);
    }
    for (const name of trailingOrder) {
        const input = byName.get(name);
        if (input) desired.push(input);
    }

    const alreadyOrdered = desired.length === node.inputs.length
        && desired.every((input, slot) => node.inputs[slot] === input);
    if (alreadyOrdered) return false;

    const snapshot = linkSnapshot || snapshotIncomingInputLinks(node);
    node.inputs.splice(0, node.inputs.length, ...desired);
    restoreIncomingInputLinks(node, snapshot);
    return true;
}

function renameInputPreservingLink(input, name) {
    if (!input || !name || String(input.name || "") === name) return false;
    input.name = name;
    if (typeof input.label === "string" && /^ref_audio(?:_[1-3])?$/.test(input.label)) {
        input.label = name;
    }
    return true;
}

function migrateLegacyStandaloneAudio(node, linkSnapshot = null) {
    // v14.64/14.65 kept the old single `ref_audio` socket as a backend alias.
    // New nodes should not show it. When loading an older workflow with a cable
    // on that socket, rename the socket in place to ref_audio_1 so the cable is
    // preserved and the workflow joins the new dynamic group cleanly.
    const legacy = findInputEntry(node, "ref_audio");
    if (!legacy) return false;

    const canonical = findInputEntry(node, "ref_audio_1");
    if (!inputConnectedDuringSync(linkSnapshot, legacy.input)) {
        try {
            node.removeInput(legacy.slot);
            return true;
        } catch (_) {
            return false;
        }
    }

    if (canonical && !inputConnectedDuringSync(linkSnapshot, canonical.input)) {
        try {
            node.removeInput(canonical.slot);
        } catch (_) {
            return false;
        }
    } else if (canonical && inputConnectedDuringSync(linkSnapshot, canonical.input)) {
        // Extremely unusual transitional workflow with both sockets connected:
        // keep both rather than destroying either cable. Backend compatibility
        // remains authoritative for this one legacy edge case.
        return false;
    }

    return renameInputPreservingLink(legacy.input, "ref_audio_1");
}

function highestConnectedIndex(node, regex, maxIndex) {
    let highest = 0;
    for (const input of node?.inputs || []) {
        const match = String(input?.name || "").match(regex);
        if (!match || !inputConnected(input)) continue;
        const index = Number(match[1]);
        if (Number.isInteger(index) && index >= 1 && index <= maxIndex) {
            highest = Math.max(highest, index);
        }
    }
    return highest;
}

function desiredGlobalDynamicSlots(node, runtime, regex, limit, kind, linkSnapshot = null) {
    const reserved = localSlotReservations(runtime, kind);
    const connected = new Set();
    let highestConnected = 0;
    for (const input of node?.inputs || []) {
        const match = String(input?.name || "").match(regex);
        if (!match || !inputConnectedDuringSync(linkSnapshot, input)) continue;
        const slot = Number(match[1]);
        if (!(slot >= 1 && slot <= limit)) continue;
        connected.add(slot);
        highestConnected = Math.max(highestConnected, slot);
    }

    const desired = new Set(connected);
    // Preserve the historical numbered progression up to the highest connected
    // global slot, but skip numbers that are owned locally.
    for (let slot = 1; slot <= highestConnected; slot++) {
        if (!reserved.has(slot)) desired.add(slot);
    }
    // Always expose exactly the next available free global slot. If Local Video 1
    // owns slot 1, for example, the first offered global socket becomes Video 2.
    for (let slot = highestConnected + 1; slot <= limit; slot++) {
        if (!reserved.has(slot) && !connected.has(slot)) {
            desired.add(slot);
            break;
        }
    }
    return desired;
}

function syncDynamicAVReferenceInputs(node, runtime = null) {
    if (!node || node.__h3AVRefSyncing) return;
    runtime = runtime || node.__h3Extender || null;
    node.__h3AVRefSyncing = true;
    let changed = false;
    const linkSnapshot = snapshotIncomingInputLinks(node);
    try {
        changed = migrateLegacyStandaloneAudio(node, linkSnapshot) || changed;

        // ---- Standalone audio refs -------------------------------------------------
        // Classic autogrow: always show ref_audio_1, then one free socket after
        // the highest connected audio, up to H3's three-audio limit. Connected
        // higher slots are never removed, so loading sparse/older workflows does
        // not destroy cables.
        const desiredAudioSlots = desiredGlobalDynamicSlots(
            node, runtime, REF_AUDIO_RE, MAX_STANDALONE_AUDIO_REFS, "audio", linkSnapshot
        );
        for (let i = 1; i <= MAX_STANDALONE_AUDIO_REFS; i++) {
            const name = `ref_audio_${i}`;
            if (desiredAudioSlots.has(i)) {
                changed = addDynamicRefInput(
                    node,
                    name,
                    "AUDIO",
                    `Optional MiniMax H3 standalone reference audio ${i}.`,
                ) || changed;
            } else {
                changed = removeDynamicRefInput(node, name, linkSnapshot) || changed;
            }
        }

        // ---- Paired video + soundtrack refs ---------------------------------------
        // Stable logical Video slots: never compact or rename a connected Video N.
        // Connecting Video N reveals its same-numbered optional soundtrack and the
        // next video socket. A soundtrack with an existing cable is also preserved
        // even if its video is temporarily disconnected, allowing the user to fix
        // the pair instead of silently losing the cable.
        const desiredVideoSlots = desiredGlobalDynamicSlots(
            node, runtime, REF_VIDEO_RE, MAX_VIDEO_REFS, "video", linkSnapshot
        );

        for (let i = 1; i <= MAX_VIDEO_REFS; i++) {
            const videoName = `ref_video_${i}`;
            const fpsName = `ref_video_fps_${i}`;
            const audioName = `ref_video_audio_${i}`;
            const videoEntry = findInputEntry(node, videoName);
            const fpsEntry = findInputEntry(node, fpsName);
            const audioEntry = findInputEntry(node, audioName);
            const videoIsConnected = inputConnectedDuringSync(linkSnapshot, videoEntry?.input);
            const fpsIsConnected = inputConnectedDuringSync(linkSnapshot, fpsEntry?.input);
            const audioIsConnected = inputConnectedDuringSync(linkSnapshot, audioEntry?.input);
            const companionConnected = fpsIsConnected || audioIsConnected;

            // Preserve the numbered video socket if one of its companion cables
            // is still connected, so dynamic cleanup never strands an FPS/audio
            // cable without a matching Video N socket.
            if (desiredVideoSlots.has(i) || videoIsConnected || companionConnected) {
                changed = addDynamicRefInput(
                    node,
                    videoName,
                    "IMAGE",
                    `Optional MiniMax H3 reference video ${i} as an IMAGE frame batch. Connect the matching fps output from Get Video Components when the source is not already 24 fps. Use <Video ${i}> in prompts.`,
                ) || changed;
            } else {
                changed = removeDynamicRefInput(node, videoName, linkSnapshot) || changed;
            }

            // Re-read after potential video insertion/removal.
            const liveVideo = findInputEntry(node, videoName);
            const liveFps = findInputEntry(node, fpsName);
            const liveAudio = findInputEntry(node, audioName);
            const liveVideoConnected = inputConnectedDuringSync(linkSnapshot, liveVideo?.input);
            const liveFpsConnected = inputConnectedDuringSync(linkSnapshot, liveFps?.input);
            const liveAudioConnected = inputConnectedDuringSync(linkSnapshot, liveAudio?.input);

            // Once Video N is connected, expose both companion inputs directly:
            // FLOAT fps from Get Video Components + optional matching soundtrack.
            // Connected companion sockets are preserved during temporary rewiring.
            if (liveVideoConnected || liveFpsConnected) {
                changed = addDynamicRefInput(
                    node,
                    fpsName,
                    "FLOAT",
                    `Source FPS of ref_video_${i}. Connect Get Video Components → fps. Leave disconnected only when the IMAGE batch is already 24 fps.`,
                ) || changed;
            } else {
                changed = removeDynamicRefInput(node, fpsName, linkSnapshot) || changed;
            }

            if (liveVideoConnected || liveAudioConnected) {
                changed = addDynamicRefInput(
                    node,
                    audioName,
                    "AUDIO",
                    `Optional soundtrack of ref_video_${i}.`,
                ) || changed;
            } else {
                changed = removeDynamicRefInput(node, audioName, linkSnapshot) || changed;
            }
        }

        changed = normalizeDynamicReferenceInputOrder(node, linkSnapshot) || changed;
        if (changed) node.graph?.setDirtyCanvas(true, true);
    } finally {
        node.__h3AVRefSyncing = false;
    }
}

function deferDynamicAVReferenceSync(node) {
    if (!node || node.__h3AVRefSyncQueued) return;
    node.__h3AVRefSyncQueued = true;
    requestAnimationFrame(() => {
        node.__h3AVRefSyncQueued = false;
        syncDynamicAVReferenceInputs(node);
    });
}

function randomSeed() {
    try {
        const a = new Uint32Array(2);
        crypto.getRandomValues(a);
        // stay inside JS exact-integer range
        return Number((BigInt(a[0]) << 21n) ^ BigInt(a[1] & 0x1fffff));
    } catch (_) {
        return Math.floor(Math.random() * Number.MAX_SAFE_INTEGER);
    }
}

function normalizeColorAdjustment(value) {
    const c = value && typeof value === "object" ? value : {};
    const clamp = (v, lo, hi, fallback) => {
        const n = Number(v);
        return Math.max(lo, Math.min(hi, Number.isFinite(n) ? n : fallback));
    };
    return {
        saturation: clamp(c.saturation, 0, 200, 100),
        contrast: clamp(c.contrast, 50, 150, 100),
        brightness: clamp(c.brightness, 50, 150, 100),
    };
}

function colorAdjustmentIsNeutral(value) {
    const c = normalizeColorAdjustment(value);
    return [c.saturation, c.contrast, c.brightness].every((v) => Math.abs(v - 100) < 1e-6);
}

function cssColorFilter(value) {
    const c = normalizeColorAdjustment(value);
    return `saturate(${c.saturation}%) contrast(${c.contrast}%) brightness(${c.brightness}%)`;
}

function normalizeClipLora(value) {
    const raw = value && typeof value === "object" ? value : {};
    const candidate = raw.strength ?? raw.strength_model ?? 1.0;
    const n = Number(candidate);
    const strength = Number.isFinite(n) ? Math.max(-100, Math.min(100, n)) : 1.0;
    return {
        name: String(raw.name || "").trim(),
        strength,
    };
}

function normalizeClipLoras(value, legacy = null) {
    let source = Array.isArray(value) ? value : [];
    if (!source.length && legacy && typeof legacy === "object") source = [legacy];
    return source
        .map((entry) => normalizeClipLora(entry))
        .filter((entry) => Boolean(entry.name));
}

function h3FrameCountForDuration(duration) {
    const rawFrames = Math.max(5, Math.round(Math.max(0.25, Number(duration || 10)) * 24));
    let aligned = rawFrames;
    while (aligned % 17 !== 5) aligned++;
    return aligned;
}

function normalizeGuideFrameIdx(value) {
    const n = Number(value);
    if (!Number.isFinite(n)) return 0;
    return Math.max(-9999, Math.min(9999, Math.trunc(n)));
}

function normalizeGuideList(clip) {
    const raw = Array.isArray(clip?.guides)
        ? clip.guides
        : (normalizeRefDescriptor(clip?.guide_frame)
            ? [{ frame: clip.guide_frame, frame_idx: clip?.guide_frame_idx ?? 0 }]
            : []);
    const out = [];
    for (const item of raw.slice(0, MAX_FL2VA_GUIDES)) {
        const frame = normalizeRefDescriptor(item?.frame ?? item?.guide_frame);
        if (!frame) continue;
        out.push({
            frame,
            frame_idx: normalizeGuideFrameIdx(item?.frame_idx ?? item?.guide_frame_idx ?? 0),
        });
    }
    return out;
}

function newClip(index) {
    return {
        id: `clip_${index + 1}_${Date.now().toString(36)}`,
        name: "",
        prompt: "",
        seed: randomSeed(),
        seed_mode: "randomize",
        duration: 10.0,
        validated: false,
        color_adjustment: normalizeColorAdjustment(),
        loras: [],
        local_refs: emptyLocalRefs(),
        first_frame: null,
        last_frame: null,
        guides: [],
        first_source: "manual",
    };
}

function normalizeClipList(rawClips) {
    const clips = Array.isArray(rawClips) && rawClips.length ? rawClips : [newClip(0)];
    return clips.map((c, i) => ({
        id: String(c?.id || `clip_${i + 1}`),
        name: String(c?.name || ""),
        prompt: String(c?.prompt || ""),
        seed: Math.max(0, Math.min(Number.MAX_SAFE_INTEGER, Number(c?.seed || 0))),
        seed_mode: ["randomize", "fixed", "increment", "decrement"].includes(String(c?.seed_mode))
            ? String(c.seed_mode)
            : "randomize",
        duration: Math.max(0.25, Math.min(150, Number(c?.duration || 10))),
        validated: Boolean(c?.validated),
        color_adjustment: normalizeColorAdjustment(c?.color_adjustment),
        loras: normalizeClipLoras(c?.loras, c?.lora),
        local_refs: normalizeLocalRefs(c?.local_refs),
        first_frame: normalizeRefDescriptor(c?.first_frame),
        last_frame: normalizeRefDescriptor(c?.last_frame),
        guides: normalizeGuideList(c),
        first_source: (i > 0 && String(c?.first_source || "manual") === "previous_clip")
            ? "previous_clip"
            : "manual",
    }));
}

function blankModeClips() {
    return [newClip(0)];
}

function ensureModeClipState(state) {
    if (!state || typeof state !== "object") return state;
    const activeMode = String(state.generation_mode || "ref2va") === "fl2va" ? "fl2va" : "ref2va";
    if (!state.mode_clips || typeof state.mode_clips !== "object") state.mode_clips = {};
    if (!Array.isArray(state.mode_clips.ref2va) || !state.mode_clips.ref2va.length) {
        state.mode_clips.ref2va = activeMode === "ref2va" && Array.isArray(state.clips) && state.clips.length
            ? state.clips
            : blankModeClips();
    }
    if (!Array.isArray(state.mode_clips.fl2va) || !state.mode_clips.fl2va.length) {
        state.mode_clips.fl2va = activeMode === "fl2va" && Array.isArray(state.clips) && state.clips.length
            ? state.clips
            : blankModeClips();
    }
    state.mode_clips[activeMode] = Array.isArray(state.clips) && state.clips.length
        ? state.clips
        : state.mode_clips[activeMode];
    state.clips = state.mode_clips[activeMode];
    return state;
}

function activateModeState(state, mode) {
    ensureModeClipState(state);
    const current = String(state.generation_mode || "ref2va") === "fl2va" ? "fl2va" : "ref2va";
    const next = String(mode || "ref2va") === "fl2va" ? "fl2va" : "ref2va";
    state.mode_clips[current] = state.clips;
    state.generation_mode = next;
    if (!Array.isArray(state.mode_clips[next]) || !state.mode_clips[next].length) {
        state.mode_clips[next] = blankModeClips();
    }
    state.clips = state.mode_clips[next];
    return state;
}

function normalizedManualResolution(value) {
    const width = Number(value?.width || 0);
    const height = Number(value?.height || 0);
    if (!(width > 0) || !(height > 0)) return null;
    return { width, height };
}

function normalizedContinueVideoResize(value) {
    const rawMode = String(value?.mode || "original").toLowerCase();
    const mode = ["original", "auto", "manual"].includes(rawMode) ? rawMode : "original";
    const megapixels = Math.max(0.01, Math.min(16.0, Number(value?.megapixels ?? DEFAULT_MEGAPIXELS) || DEFAULT_MEGAPIXELS));
    const width = Math.max(32, Math.min(MAX_RESOLUTION, Math.trunc(Number(value?.width || 896)) || 896));
    const height = Math.max(32, Math.min(MAX_RESOLUTION, Math.trunc(Number(value?.height || 576)) || 576));
    return { mode, megapixels, width, height };
}

function continueVideoWorkingResolution(runtime, source = activeContinueVideoDescriptor(runtime)) {
    if (!source || !(Number(source.width) > 0) || !(Number(source.height) > 0)) return null;
    const resize = normalizedContinueVideoResize(runtime?.state?.continue_video_resize);
    if (resize.mode === "auto") {
        const resolved = autoResolutionFromDimensions(source.width, source.height, resize.megapixels);
        return resolved ? { ...resolved, mode: "auto", compatible: true } : null;
    }
    if (resize.mode === "manual") {
        const resolved = effectiveManualResolution(resize.width, resize.height);
        return { ...resolved, mode: "manual", compatible: true };
    }
    const width = Math.trunc(Number(source.width || 0));
    const height = Math.trunc(Number(source.height || 0));
    const compatible = width >= 32 && height >= 32 && width <= MAX_RESOLUTION && height <= MAX_RESOLUTION
        && (width % 16) === 0 && (height % 16) === 0;
    return { width, height, mode: "original", compatible };
}

function parseState(raw) {
    try {
        const p = JSON.parse(raw || "{}");
        const legacyArray = Array.isArray(p);
        const payload = legacyArray ? { clips: p } : (p && typeof p === "object" ? p : {});
        const generationMode = String(payload?.generation_mode || "ref2va") === "fl2va" ? "fl2va" : "ref2va";
        const motionContext = boolValue(payload?.motion_context, true);
        const rawActive = Array.isArray(payload?.clips) && payload.clips.length ? payload.clips : null;
        const savedModes = payload?.mode_clips && typeof payload.mode_clips === "object"
            ? payload.mode_clips
            : {};

        // `clips` is always the authoritative active-mode payload sent to the
        // backend. `mode_clips` is frontend/workflow state only and keeps the
        // inactive mode completely independent while switching REF2VA <-> FL2VA.
        const ref2vaClips = generationMode === "ref2va" && rawActive
            ? normalizeClipList(rawActive)
            : (Array.isArray(savedModes?.ref2va) && savedModes.ref2va.length
                ? normalizeClipList(savedModes.ref2va)
                : blankModeClips());
        const fl2vaClips = generationMode === "fl2va" && rawActive
            ? normalizeClipList(rawActive)
            : (Array.isArray(savedModes?.fl2va) && savedModes.fl2va.length
                ? normalizeClipList(savedModes.fl2va)
                : blankModeClips());
        const activeClips = generationMode === "fl2va" ? fl2vaClips : ref2vaClips;
        const causalLineage = Array.isArray(payload?.causal_lineage)
            ? payload.causal_lineage.map((value) => String(value)).filter(Boolean)
            : ref2vaClips.map((clip) => String(clip.id));

        return {
            version: 2,
            generation_mode: generationMode,
            motion_context: motionContext,
            causal_lineage: causalLineage,
            load_token: String(payload?.project_load_token || ""),
            prompt_pack_signature: String(payload?.prompt_pack_signature || ""),
            // Execution-only cache-buster persisted in the native clips_json widget.
            // It changes only after a resumable Full Batch stop so a fixed seed
            // cannot make ComfyUI reuse the just-finished Extender output instead
            // of entering the backend again to resume the checkpoint.
            resume_nonce: String(payload?.resume_nonce || ""),
            manual_resolution: normalizedManualResolution(payload?.manual_resolution),
            continue_existing_video: normalizeMediaDescriptor(payload?.continue_existing_video, "video"),
            continue_video_resize: payload?.continue_video_resize && typeof payload.continue_video_resize === "object"
                ? normalizedContinueVideoResize(payload.continue_video_resize)
                : null,
            clips: activeClips,
            mode_clips: {
                ref2va: ref2vaClips,
                fl2va: fl2vaClips,
            },
        };
    } catch (_) {}
    const ref2vaClips = blankModeClips();
    return {
        version: 2,
        generation_mode: "ref2va",
        motion_context: true,
        causal_lineage: ref2vaClips.map((clip) => String(clip.id)),
        load_token: "",
        prompt_pack_signature: "",
        resume_nonce: "",
        manual_resolution: null,
        continue_existing_video: null,
        continue_video_resize: null,
        clips: ref2vaClips,
        mode_clips: { ref2va: ref2vaClips, fl2va: blankModeClips() },
    };
}

function serializeState(state) {
    ensureModeClipState(state);
    const mode = state?.generation_mode === "fl2va" ? "fl2va" : "ref2va";
    state.mode_clips[mode] = state.clips;
    const payload = {
        version: 2,
        generation_mode: mode,
        motion_context: state?.motion_context !== false,
        causal_lineage: Array.isArray(state?.causal_lineage) ? state.causal_lineage.map(String) : [],
        clips: state.clips,
        mode_clips: {
            ref2va: state.mode_clips.ref2va,
            fl2va: state.mode_clips.fl2va,
        },
    };
    const sourceVideo = continueVideoDescriptor(state);
    if (sourceVideo) payload.continue_existing_video = sourceVideo;
    if (state?.continue_video_resize) payload.continue_video_resize = normalizedContinueVideoResize(state.continue_video_resize);
    const manualResolution = normalizedManualResolution(state?.manual_resolution);
    if (manualResolution) payload.manual_resolution = manualResolution;
    if (state?.load_token) payload.project_load_token = String(state.load_token);
    if (state?.prompt_pack_signature) payload.prompt_pack_signature = String(state.prompt_pack_signature);
    if (state?.resume_nonce) payload.resume_nonce = String(state.resume_nonce);
    return JSON.stringify(payload);
}

function serializeProjectState(state) {
    // Portable .ext projects intentionally remain single-mode. This preserves
    // the existing archive/cache contract and avoids embedding inactive FL2VA
    // frames in a Ref2VA project (or vice versa). Old projects without a mode
    // marker are still interpreted as Ref2VA by the backend.
    ensureModeClipState(state);
    const mode = state?.generation_mode === "fl2va" ? "fl2va" : "ref2va";
    const payload = {
        version: 2,
        generation_mode: mode,
        motion_context: state?.motion_context !== false,
        causal_lineage: Array.isArray(state?.causal_lineage) ? state.causal_lineage.map(String) : [],
        clips: state.clips,
    };
    const sourceVideo = continueVideoDescriptor(state);
    if (sourceVideo) payload.continue_existing_video = sourceVideo;
    if (state?.continue_video_resize) payload.continue_video_resize = normalizedContinueVideoResize(state.continue_video_resize);
    if (state?.load_token) payload.project_load_token = String(state.load_token);
    if (state?.prompt_pack_signature) payload.prompt_pack_signature = String(state.prompt_pack_signature);
    if (state?.resume_nonce) payload.resume_nonce = String(state.resume_nonce);
    return JSON.stringify(payload);
}

function mergeActiveStateJson(runtime, raw, explicitMode = null) {
    const incoming = parseState(raw);
    const incomingMotion = explicitMotionContextFromStateJson(raw);
    if (!runtime?.state) return incoming;
    ensureModeClipState(runtime.state);
    const mode = String(explicitMode || incoming.generation_mode || runtime.state.generation_mode || "ref2va") === "fl2va"
        ? "fl2va"
        : "ref2va";
    const incomingClips = incoming.generation_mode === mode
        ? incoming.clips
        : incoming.mode_clips?.[mode];
    runtime.state.mode_clips[mode] = Array.isArray(incomingClips) && incomingClips.length
        ? incomingClips
        : blankModeClips();
    runtime.state.generation_mode = mode;
    if (incomingMotion !== null) runtime.state.motion_context = incomingMotion;
    runtime.state.clips = runtime.state.mode_clips[mode];
    runtime.state.load_token = incoming.load_token || runtime.state.load_token || "";
    runtime.state.prompt_pack_signature = incoming.prompt_pack_signature || "";
    runtime.state.resume_nonce = incoming.resume_nonce || runtime.state.resume_nonce || "";
    runtime.state.manual_resolution = normalizedManualResolution(incoming.manual_resolution)
        || normalizedManualResolution(runtime.state.manual_resolution);
    runtime.state.continue_existing_video = continueVideoDescriptor(incoming)
        || continueVideoDescriptor(runtime.state);
    if (incoming.continue_video_resize) {
        runtime.state.continue_video_resize = normalizedContinueVideoResize(incoming.continue_video_resize);
    }
    return runtime.state;
}

async function refreshLoraNames(node, runtime) {
    if (!node || !runtime || runtime.loraListLoading) return;
    runtime.loraListLoading = true;
    try {
        const response = await fetch(api.apiURL("/h3_extender/loras"), { cache: "no-store" });
        const payload = await response.json().catch(() => ({}));
        if (!response.ok || !payload?.ok) {
            throw new Error(payload?.error || `LoRA list failed (${response.status})`);
        }
        runtime.loraNames = Array.isArray(payload?.loras)
            ? payload.loras.map((name) => String(name)).filter(Boolean)
            : [];
        runtime.loraListError = "";
    } catch (error) {
        runtime.loraNames = [];
        runtime.loraListError = String(error?.message || error);
    } finally {
        runtime.loraListLoading = false;
        runtime.loraListLoaded = true;
        render(node, runtime);
    }
}

function validatedPrefixFromState(state) {
    if (randomAccessMode(state)) {
        return (state?.clips || []).filter((clip) => Boolean(clip?.validated)).length;
    }
    let count = 0;
    for (const clip of state?.clips || []) {
        if (!clip?.validated) break;
        count += 1;
    }
    return count;
}

async function restoreCacheState(node, runtime) {
    if (!node || !runtime || runtime.hydrating || runtime.cacheStateRequestRunning) return;

    const requestEpoch = Number(runtime.cacheStateEpoch || 0);
    runtime.cacheStateRequestRunning = true;
    try {
        const params = new URLSearchParams();
        params.set("owner_id", String(node.id));
        params.set("mode", String(runtime.state?.generation_mode || getWidget(node, "generation_mode")?.value || "ref2va"));
        params.set("motion_context", runtime.state?.motion_context === false ? "false" : "true");
        const response = await fetch(
            api.apiURL("/h3_extender/cache_state?" + params.toString())
        );
        if (!response.ok) return;

        const payload = await response.json();
        if (!payload?.found) return;
        // New Project can invalidate a startup cache-state request while its
        // fetch is in flight. Never let that stale response repopulate the
        // freshly cleared project UI.
        if (requestEpoch !== Number(runtime.cacheStateEpoch || 0)) return;

        // Do not overwrite live execution information if generation started
        // while the startup request was in flight.
        if (["preparing", "sampling", "refining", "complete"].includes(String(runtime.activePhase || ""))) {
            return;
        }

        runtime.cachedCount = Number(payload.cached_count || 0);
        runtime.validatedCount = Number(payload.validated_count || 0);
        runtime.cachedClipIds = new Set(Array.isArray(payload.cached_clip_ids) ? payload.cached_clip_ids.map(String) : []);
        runtime.validatedClipIds = new Set(Array.isArray(payload.validated_clip_ids) ? payload.validated_clip_ids.map(String) : []);
        runtime.computedIndices = new Set(
            Array.isArray(payload.computed_indices)
                ? payload.computed_indices.map((value) => Number(value)).filter((value) => Number.isInteger(value) && value >= 0)
                : []
        );
        runtime.computedClipIds = new Set(
            Array.isArray(payload.computed_clip_ids) ? payload.computed_clip_ids.map(String) : []
        );
        runtime.checkpointActive = Boolean(payload.checkpoint_active);
        runtime.checkpointInterrupted = Boolean(payload.checkpoint_interrupted);
        runtime.checkpointSnapshotCount = Number(payload.checkpoint_snapshot_count || 0);
        runtime.continuitySignatures = new Map(
            Object.entries(payload?.continuity_signatures || {}).map(([key, value]) => [String(key), String(value || "")]).filter(([, value]) => Boolean(value))
        );
        const activeMode = String(runtime.state?.generation_mode || "ref2va") === "fl2va" ? "fl2va" : "ref2va";
        if (randomAccessMode(runtime.state)) {
            for (const clip of runtime.state?.clips || []) {
                clip.validated = runtime.validatedClipIds.has(String(clip.id));
            }
        } else {
            const payloadOrder = Array.isArray(payload.cached_clip_ids) ? payload.cached_clip_ids.map(String) : [];
            const cachedOrder = payloadOrder.length
                ? payloadOrder
                : (Array.isArray(runtime.state?.causal_lineage) ? runtime.state.causal_lineage.map(String) : []);
            if (payloadOrder.length) runtime.state.causal_lineage = payloadOrder.slice();
            const currentOrder = (runtime.state?.clips || []).map((clip) => String(clip.id));
            let safePrefix = Number(runtime.validatedCount || 0);
            if (cachedOrder.length) {
                let commonPrefix = 0;
                while (
                    commonPrefix < cachedOrder.length
                    && commonPrefix < currentOrder.length
                    && cachedOrder[commonPrefix] === currentOrder[commonPrefix]
                ) commonPrefix += 1;
                safePrefix = Math.min(safePrefix, commonPrefix);
                runtime.cachedCount = Math.min(Number(runtime.cachedCount || 0), commonPrefix);
            }
            runtime.validatedCount = safePrefix;
            for (let i = 0; i < (runtime.state?.clips || []).length; i++) {
                runtime.state.clips[i].validated = i < safePrefix;
            }
        }
        snapshotModeValidation(runtime);
        runtime.jsonWidget.value = serializeState(runtime.state);
        const restoredW = Number(payload.resolved_width || 0);
        const restoredH = Number(payload.resolved_height || 0);
        if (restoredW > 0 && restoredH > 0) {
            // Cache restore is informational only. Do not overwrite live
            // resolution controls: outside an explicit .ext Load the user is
            // free to change Auto/MP or Manual width/height at any time.
            runtime.expectedResolution = { width: restoredW, height: restoredH };
        }
        runtime.cacheStateRestored = true;
        const resolutionText = restoredW > 0 && restoredH > 0
            ? ` | project ${restoredW}x${restoredH}`
            : "";
        runtime.statusText =
            `Restored cache${resolutionText} | cached ${runtime.cachedCount}/${runtime.state.clips.length} | ` +
            `validated ${runtime.validatedCount}` +
            (runtime.checkpointActive ? ` | resumable checkpoint ${runtime.checkpointSnapshotCount || ""}` : "");
        syncResolutionAndInvalidate(node, runtime);
        render(node, runtime);
        node.graph?.setDirtyCanvas(true, true);
    } catch (_) {
        // Cache-state restoration is visual convenience only. Never block UI load.
    } finally {
        runtime.cacheStateRequestRunning = false;
    }
}

async function discardComputedClip(node, runtime, clipIndex) {
    if (!node || !runtime || runtime.discardComputedBusy) return;
    const index = Number(clipIndex);
    const clip = runtime.state?.clips?.[index];
    if (!clip || !Number.isInteger(index) || index < 0) return;

    runtime.discardComputedBusy = true;
    render(node, runtime);
    try {
        const generationMode = String(runtime.state?.generation_mode || "ref2va") === "fl2va" ? "fl2va" : "ref2va";
        const body = {
            owner_id: String(node.id),
            generation_mode: generationMode,
            motion_context: runtime.state?.motion_context !== false,
            clip_index: index,
            clip_id: String(clip.id || ""),
            clip_ids: (runtime.state?.clips || []).map((item) => String(item?.id || "")),
        };
        const response = await fetch(api.apiURL("/h3_extender/discard_computed"), {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
        });
        const payload = await response.json().catch(() => ({}));
        if (!response.ok || !payload?.ok) {
            throw new Error(payload?.error || `Discard checkpoint failed (${response.status})`);
        }

        runtime.cachedCount = Number(payload.cached_count || 0);
        runtime.validatedCount = Number(payload.validated_count || 0);
        runtime.cachedClipIds = new Set(Array.isArray(payload.cached_clip_ids) ? payload.cached_clip_ids.map(String) : []);
        runtime.validatedClipIds = new Set(Array.isArray(payload.validated_clip_ids) ? payload.validated_clip_ids.map(String) : []);
        runtime.computedIndices = new Set(
            Array.isArray(payload.computed_indices)
                ? payload.computed_indices.map((value) => Number(value)).filter((value) => Number.isInteger(value) && value >= 0)
                : []
        );
        runtime.computedClipIds = new Set(
            Array.isArray(payload.computed_clip_ids) ? payload.computed_clip_ids.map(String) : []
        );
        runtime.checkpointActive = Boolean(payload.checkpoint_active);
        runtime.checkpointInterrupted = Boolean(payload.checkpoint_interrupted);
        runtime.checkpointSnapshotCount = Number(payload.checkpoint_snapshot_count || 0);

        if (generationMode === "ref2va" && runtime.state?.motion_context !== false) {
            // Ref2VA Motion Context is causal: rerolling this checkpoint makes
            // every following cached result unusable.
            invalidateFrom(runtime.state, index);
        } else {
            // Random-access modes use the exact clip IDs returned by the backend.
            // FL2VA may include Previous-linked dependants; independent Ref2VA
            // always returns only the requested clip.
            const discardedIds = new Set(
                Array.isArray(payload.discarded_clip_ids)
                    ? payload.discarded_clip_ids.map(String)
                    : [String(clip.id || "")]
            );
            for (const item of runtime.state?.clips || []) {
                if (discardedIds.has(String(item?.id || ""))) {
                    item.validated = false;
                    runtime.validatedClipIds.delete(String(item.id));
                }
            }
        }
        // The discard happened through an HTTP route, outside ComfyUI's executor.
        // The visible clip state can remain byte-identical (computed clips are
        // already unvalidated), so bump the same harmless nonce used by resume
        // to guarantee the next Queue sees the mutated disk checkpoint.
        runtime.state.resume_nonce = `${Date.now()}_${Math.random().toString(36).slice(2, 10)}`;
        updateHidden(node, runtime);
        const discardedCount = Array.isArray(payload.discarded_clip_ids)
            ? payload.discarded_clip_ids.length
            : 1;
        runtime.statusText = generationMode === "ref2va"
            ? (runtime.state?.motion_context !== false
                ? `Clip ${index + 1} checkpoint discarded — Ref2VA will rerender from this clip`
                : `Clip ${index + 1} checkpoint discarded — only this independent Ref2VA clip will rerender`)
            : (discardedCount > 1
                ? `FL2VA clip ${index + 1} checkpoint discarded — ${discardedCount - 1} Previous-linked dependent clip(s) also decomputed`
                : `FL2VA clip ${index + 1} checkpoint discarded — this plan will rerender`);
        return true;
    } catch (error) {
        runtime.statusText = `Checkpoint discard failed: ${String(error?.message || error)}`;
        return false;
    } finally {
        runtime.discardComputedBusy = false;
        render(node, runtime);
        node.graph?.setDirtyCanvas(true, true);
    }
}

async function requestFullBatchInterrupt(node, runtime) {
    if (!node || !runtime || runtime.interruptRequested || runtime.interruptRequestBusy) return;
    const runMode = String(getWidget(node, "run_mode")?.value || "clip_by_clip");
    const active = ["preparing", "sampling", "refining", "complete"].includes(String(runtime.activePhase || ""));
    if (runMode !== "full_batch" || !active) return;

    runtime.interruptRequestBusy = true;
    runtime.interruptRequested = true;
    runtime.statusText = "Interrupt requested — finishing current clip safely…";
    render(node, runtime);
    try {
        const response = await fetch(api.apiURL("/h3_extender/full_batch_interrupt"), {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                owner_id: String(node.id),
                generation_mode: String(runtime.state?.generation_mode || "ref2va"),
            }),
        });
        const payload = await response.json().catch(() => ({}));
        if (!response.ok || !payload?.ok) {
            throw new Error(payload?.error || `Interrupt request failed (${response.status})`);
        }
    } catch (error) {
        runtime.interruptRequested = false;
        runtime.statusText = `Interrupt request failed: ${String(error?.message || error)}`;
    } finally {
        runtime.interruptRequestBusy = false;
        render(node, runtime);
    }
}

function getWidget(node, name) {
    return node?.widgets?.find((w) => w?.name === name);
}

function effectiveManualResolution(width, height) {
    const step = 32;
    const w = Math.max(step, Math.min(MAX_RESOLUTION, Math.floor(Number(width || 0) / step) * step));
    const h = Math.max(step, Math.min(MAX_RESOLUTION, Math.floor(Number(height || 0) / step) * step));
    return { width: w, height: h };
}

function pythonRound(value) {
    // Python round() uses bankers rounding for exact .5 ties; match the
    // backend so the visible mirror can never disagree by a latent-grid step.
    const x = Number(value);
    if (!Number.isFinite(x)) return 0;
    const floor = Math.floor(x);
    const frac = x - floor;
    if (Math.abs(frac - 0.5) < 1e-12) return (floor % 2 === 0) ? floor : floor + 1;
    return Math.round(x);
}

function refinedResolutionFromBase(width, height, scale) {
    const base = effectiveManualResolution(width, height);
    const s = Math.max(1.0, Number(scale || 1.0));
    return {
        width: Math.max(32, pythonRound((base.width * s) / 32.0) * 32),
        height: Math.max(32, pythonRound((base.height * s) / 32.0) * 32),
    };
}

function currentRefineTargetResolution(node, runtime) {
    const width = Number(getWidget(node, "width")?.value || runtime?.resolvedWidth || runtime?.expectedResolution?.width || 0);
    const height = Number(getWidget(node, "height")?.value || runtime?.resolvedHeight || runtime?.expectedResolution?.height || 0);
    if (!(width > 0) || !(height > 0)) return null;
    return refinedResolutionFromBase(width, height, Number(runtime?.refineScaleWidget?.value ?? 1.5));
}

function autoResolutionFromDimensions(srcWidth, srcHeight, megapixels) {
    const srcW = Number(srcWidth || 0);
    const srcH = Number(srcHeight || 0);
    if (!(srcW > 0) || !(srcH > 0)) return null;

    const mp = Math.max(0.01, Math.min(16.0, Number(megapixels ?? DEFAULT_MEGAPIXELS)));
    const total = mp * 1024.0 * 1024.0;
    const scale = Math.sqrt(total / (srcW * srcH));
    let scaledW = srcW * scale;
    let scaledH = srcH * scale;

    if (scaledW > MAX_RESOLUTION || scaledH > MAX_RESOLUTION) {
        const shrink = Math.min(MAX_RESOLUTION / scaledW, MAX_RESOLUTION / scaledH);
        scaledW *= shrink;
        scaledH *= shrink;
    }

    // H3 32-pixel canvas. Auto snaps downward so the resolved canvas never
    // exceeds the requested megapixel budget; Manual uses the same 32px grid.
    const step = 32;
    return {
        width: Math.max(step, Math.min(MAX_RESOLUTION, Math.floor(scaledW / step) * step)),
        height: Math.max(step, Math.min(MAX_RESOLUTION, Math.floor(scaledH / step) * step)),
    };
}

function currentGuideRefNumber(runtime) {
    const refs = runtime?.refsState?.refs || [];
    if (refs[0]) return 1;
    for (let i = 0; i < Math.min(MAX_IMAGE_REFS, refs.length); i++) {
        if (refs[i]) return i + 1;
    }
    return null;
}

function dimensionsFromFl2vaKeyframe(runtime) {
    for (const clip of runtime?.state?.clips || []) {
        for (const key of ["first_frame", "last_frame"]) {
            const ref = normalizeRefDescriptor(clip?.[key]);
            const width = Number(ref?.width || 0);
            const height = Number(ref?.height || 0);
            if (width > 0 && height > 0) return { width, height };
        }
        for (const guide of normalizeGuideList(clip)) {
            const ref = normalizeRefDescriptor(guide?.frame);
            const width = Number(ref?.width || 0);
            const height = Number(ref?.height || 0);
            if (width > 0 && height > 0) return { width, height };
        }
    }
    return null;
}

function hasAutoResolutionGuide(runtime) {
    return runtime?.state?.generation_mode === "fl2va"
        ? Boolean(dimensionsFromFl2vaKeyframe(runtime))
        : currentGuideRefNumber(runtime) != null;
}

function dimensionsFromInternalRef(runtime, refNumber) {
    const index = Number(refNumber) - 1;
    if (!runtime || !Number.isInteger(index) || index < 0 || index >= MAX_IMAGE_REFS) return null;
    const ref = runtime.refsState?.refs?.[index];
    const width = Number(ref?.width || 0);
    const height = Number(ref?.height || 0);
    return width > 0 && height > 0 ? { width, height } : null;
}

function setResolutionMirrorValues(node, runtime, width, height) {
    if (!runtime || !(width > 0) || !(height > 0)) return;
    runtime.applyingResolutionMirror = true;
    try {
        setWidgetValue(node, "width", Number(width));
        setWidgetValue(node, "height", Number(height));
    } finally {
        runtime.applyingResolutionMirror = false;
    }
}

function rememberManualResolution(node, runtime, width, height) {
    if (!runtime) return;
    if (Number(width) > 0) runtime.manualWidth = Number(width);
    if (Number(height) > 0) runtime.manualHeight = Number(height);
    if (runtime.state && runtime.manualWidth > 0 && runtime.manualHeight > 0) {
        runtime.state.manual_resolution = {
            width: Number(runtime.manualWidth),
            height: Number(runtime.manualHeight),
        };
    }
    if (node) {
        node.properties = node.properties || {};
        if (runtime.manualWidth > 0) node.properties.h3_manual_width = runtime.manualWidth;
        if (runtime.manualHeight > 0) node.properties.h3_manual_height = runtime.manualHeight;
    }
}

function persistManualResolutionFallback(node, runtime) {
    if (!node || !runtime?.state || !runtime?.jsonWidget) return;
    runtime.jsonWidget.value = serializeState(runtime.state);
    notifyWorkflowChanged(node, runtime);
    captureNativeWorkflowState(node, runtime);
}

function syncResolutionMirror(node, runtime) {
    if (!node || !runtime) return;

    const sourceVideo = activeContinueVideoDescriptor(runtime);
    const sourceWorking = continueVideoWorkingResolution(runtime, sourceVideo);
    if (sourceVideo) {
        runtime.resolutionGuide = "clip_0";
        runtime.guideSourceWidth = Number(sourceVideo.width);
        runtime.guideSourceHeight = Number(sourceVideo.height);
        runtime.resolutionFallback = false;
        runtime.resolutionMirrorActive = Boolean(sourceWorking?.compatible);
        if (sourceWorking?.compatible) {
            setResolutionMirrorValues(node, runtime, sourceWorking.width, sourceWorking.height);
            runtime.resolvedWidth = Number(sourceWorking.width);
            runtime.resolvedHeight = Number(sourceWorking.height);
            runtime.expectedResolution = { width: Number(sourceWorking.width), height: Number(sourceWorking.height) };
        } else {
            runtime.resolvedWidth = 0;
            runtime.resolvedHeight = 0;
            runtime.expectedResolution = null;
        }
        node.graph?.setDirtyCanvas(true, true);
        return;
    }

    const mode = String(getWidget(node, "resolution_mode")?.value || "auto_from_ref");
    const widthWidget = getWidget(node, "width");
    const heightWidget = getWidget(node, "height");
    if (!widthWidget || !heightWidget) return;

    if (mode === "manual") {
        if (runtime.manualWidth > 0 && runtime.manualHeight > 0) {
            setResolutionMirrorValues(node, runtime, runtime.manualWidth, runtime.manualHeight);
        }
        runtime.resolutionMirrorActive = false;
        return;
    }

    const flGuide = runtime.state?.generation_mode === "fl2va" ? dimensionsFromFl2vaKeyframe(runtime) : null;
    const guideRef = runtime.state?.generation_mode === "fl2va" ? null : currentGuideRefNumber(runtime);
    if (!flGuide && guideRef == null) {
        // Auto without an applicable keyframe/reference is the editable Manual fallback.
        if (runtime.manualWidth > 0 && runtime.manualHeight > 0) {
            setResolutionMirrorValues(node, runtime, runtime.manualWidth, runtime.manualHeight);
        }
        runtime.resolutionMirrorActive = false;
        return;
    }

    let source = flGuide || dimensionsFromInternalRef(runtime, guideRef);
    const executedGuide = /^ref_(\d+)$/.exec(String(runtime.resolutionGuide || ""));
    if (!source && executedGuide && Number(executedGuide[1]) === Number(guideRef)) {
        if (runtime.guideSourceWidth > 0 && runtime.guideSourceHeight > 0) {
            source = { width: runtime.guideSourceWidth, height: runtime.guideSourceHeight };
        }
    }

    if (!source) {
        // Internal metadata normally carries the exact source dimensions. Keep
        // the last backend result as a defensive fallback for older saved state.
        if (
            executedGuide &&
            Number(executedGuide[1]) === Number(guideRef) &&
            runtime.resolvedWidth > 0 && runtime.resolvedHeight > 0
        ) {
            setResolutionMirrorValues(node, runtime, runtime.resolvedWidth, runtime.resolvedHeight);
            runtime.resolutionMirrorActive = true;
        }
        return;
    }

    const resolved = autoResolutionFromDimensions(
        source.width,
        source.height,
        Number(getWidget(node, "megapixels")?.value ?? DEFAULT_MEGAPIXELS),
    );
    if (!resolved) return;
    runtime.guideSourceWidth = Number(source.width);
    runtime.guideSourceHeight = Number(source.height);
    setResolutionMirrorValues(node, runtime, resolved.width, resolved.height);
    runtime.resolutionMirrorActive = true;
    node.graph?.setDirtyCanvas(true, true);
}

function wrapResolutionWidgetCallbacks(node, runtime) {
    if (!node || !runtime || runtime.resolutionCallbacksInstalled) return;
    runtime.resolutionCallbacksInstalled = true;

    const widthWidget = getWidget(node, "width");
    const heightWidget = getWidget(node, "height");
    const modeWidget = getWidget(node, "resolution_mode");
    const mpWidget = getWidget(node, "megapixels");

    const wrap = (widget, handler) => {
        if (!widget) return;
        const old = widget.callback;
        widget.callback = function (value) {
            const result = old ? old.apply(this, arguments) : undefined;
            handler(value);
            return result;
        };
    };

    wrap(widthWidget, (value) => {
        if (runtime.applyingResolutionMirror) return;
        if (continueVideoDescriptor(runtime?.state)) {
            requestAnimationFrame(() => syncResolutionMirror(node, runtime));
            return;
        }
        const mode = String(modeWidget?.value || "auto_from_ref");
        if (mode === "manual" || !hasAutoResolutionGuide(runtime)) {
            // Manual edits update the independent fallback geometry.
            runtime.projectResolutionLoaded = false;
            rememberManualResolution(
                node,
                runtime,
                Number(value || widthWidget?.value || runtime.manualWidth || 896),
                runtime.manualHeight,
            );
            invalidateForResolutionChange(node, runtime);
            persistManualResolutionFallback(node, runtime);
        } else {
            requestAnimationFrame(() => syncResolutionAndInvalidate(node, runtime));
        }
    });
    wrap(heightWidget, (value) => {
        if (runtime.applyingResolutionMirror) return;
        if (continueVideoDescriptor(runtime?.state)) {
            requestAnimationFrame(() => syncResolutionMirror(node, runtime));
            return;
        }
        const mode = String(modeWidget?.value || "auto_from_ref");
        if (mode === "manual" || !hasAutoResolutionGuide(runtime)) {
            runtime.projectResolutionLoaded = false;
            rememberManualResolution(
                node,
                runtime,
                runtime.manualWidth,
                Number(value || heightWidget?.value || runtime.manualHeight || 576),
            );
            invalidateForResolutionChange(node, runtime);
            persistManualResolutionFallback(node, runtime);
        } else {
            requestAnimationFrame(() => syncResolutionAndInvalidate(node, runtime));
        }
    });
    wrap(modeWidget, (value) => {
        if (continueVideoDescriptor(runtime?.state)) {
            requestAnimationFrame(() => syncResolutionMirror(node, runtime));
            return;
        }
        runtime.projectResolutionLoaded = false;
        const mode = String(value || modeWidget?.value || "auto_from_ref");
        if (mode === "auto_from_ref" && !runtime.resolutionMirrorActive) {
            rememberManualResolution(
                node,
                runtime,
                Number(widthWidget?.value || runtime.manualWidth || 896),
                Number(heightWidget?.value || runtime.manualHeight || 576),
            );
            // Auto without a usable reference keeps the current Manual geometry
            // as its fallback. Persist it in the native clips_json state before
            // any frontend rebuild/tab restoration can fall back to stale node
            // properties or schema defaults (896x576).
            persistManualResolutionFallback(node, runtime);
        }
        requestAnimationFrame(() => syncResolutionAndInvalidate(node, runtime));
    });
    wrap(mpWidget, () => {
        if (continueVideoDescriptor(runtime?.state)) {
            requestAnimationFrame(() => syncResolutionMirror(node, runtime));
            return;
        }
        // Compatibility guard for older runtimes that may still carry the
        // one-shot projectResolutionLoaded flag. Megapixels is an Auto-only
        // control, so an explicit edit releases that legacy lock.
        if (runtime.projectResolutionLoaded) {
            runtime.projectResolutionLoaded = false;
            setWidgetValue(node, "resolution_mode", "auto_from_ref");
        }
        requestAnimationFrame(() => syncResolutionAndInvalidate(node, runtime));
    });
}

// Nodes 2.0 (Vue) can render the native multiline STRING row before our
// onNodeCreated code gets a chance to touch the widget object. Hide that row
// pre-emptively with CSS, using the same proven strategy as ComfyUI_Stem_Mixer.
// MiniMaxH3Extender keeps clips_json + refs_json as native serialized textareas.
(function injectStateJsonHideRule() {
    if (document.getElementById("h3-extender-hide-state-json")) return;
    const style = document.createElement("style");
    style.id = "h3-extender-hide-state-json";
    style.textContent = `
        .lg-node-widget:has(> [node-type="${TARGET}"] > textarea),
        .lg-node-widget:has(button[data-testid="widget-select-default-trigger"][aria-label="generation_mode"]),
        .lg-node-widget:has([aria-label="motion_context"]),
        .lg-node-widget:has([name="motion_context"]),
        .lg-node-widget:has([aria-label="refine_enabled"]),
        .lg-node-widget:has([name="refine_enabled"]),
        .lg-node-widget:has([aria-label="refine_scale"]),
        .lg-node-widget:has([name="refine_scale"]),
        .lg-node-widget:has([aria-label="refine_steps"]),
        .lg-node-widget:has([name="refine_steps"]),
        .lg-node-widget:has([aria-label="refine_denoise"]),
        .lg-node-widget:has([name="refine_denoise"]) {
            display: none !important;
        }

        /* Nodes 2.0 keeps native widget visibility in its Vue-side store, so
           changing only LiteGraph's live widget.hidden flag is not reactive.
           The Extender DOM root publishes the current mode as a per-node marker;
           these scoped rules hide only this node's context rows when Motion
           Context is inactive (Ref2VA Motion OFF) or irrelevant (FL2VA). */
        [data-node-id]:has([data-h3-hide-context-widgets="1"])
            .lg-node-widget:has([aria-label="context_length"]),
        [data-node-id]:has([data-h3-hide-context-widgets="1"])
            .lg-node-widget:has([name="context_length"]),
        [data-node-id]:has([data-h3-hide-context-widgets="1"])
            .lg-node-widget:has([aria-label="audio_context_length"]),
        [data-node-id]:has([data-h3-hide-context-widgets="1"])
            .lg-node-widget:has([name="audio_context_length"]) {
            display: none !important;
        }

        /* Clip 0 owns project geometry. While an existing-video continuation is
           active, hide the editable resolution controls in Nodes 2.0. Legacy
           receives the same visibility state through setNativeWidgetVisibility(). */
        [data-node-id]:has([data-h3-hide-resolution-widgets="1"])
            .lg-node-widget:has(button[data-testid="widget-select-default-trigger"][aria-label="resolution_mode"]),
        [data-node-id]:has([data-h3-hide-resolution-widgets="1"])
            .lg-node-widget:has([aria-label="resolution_mode"]),
        [data-node-id]:has([data-h3-hide-resolution-widgets="1"])
            .lg-node-widget:has([name="resolution_mode"]),
        [data-node-id]:has([data-h3-hide-resolution-widgets="1"])
            .lg-node-widget:has([aria-label="megapixels"]),
        [data-node-id]:has([data-h3-hide-resolution-widgets="1"])
            .lg-node-widget:has([name="megapixels"]),
        [data-node-id]:has([data-h3-hide-resolution-widgets="1"])
            .lg-node-widget:has([aria-label="width"]),
        [data-node-id]:has([data-h3-hide-resolution-widgets="1"])
            .lg-node-widget:has([name="width"]),
        [data-node-id]:has([data-h3-hide-resolution-widgets="1"])
            .lg-node-widget:has([aria-label="height"]),
        [data-node-id]:has([data-h3-hide-resolution-widgets="1"])
            .lg-node-widget:has([name="height"]) {
            display: none !important;
        }
    `;
    document.head.appendChild(style);
})();

function hideNativeWidget(node, widget) {
    if (!widget) return;

    // Modern Nodes 2.0 renders native widgets from its own Vue-side store. The
    // injected CSS above removes these rows from the DOM, and widget.hidden keeps
    // the serialized widget logically hidden. Do NOT replace computeSize or
    // computeLayoutSize here: Vue recalculates its WidgetGrid after a manual node
    // resize and those fake zero sizes make LiteGraph's following label positions
    // diverge from the actual Vue rows (notably resolution_mode).
    widget.hidden = true;
    if (globalThis.LiteGraph?.vueNodesMode === true) {
        node?.graph?.setDirtyCanvas(true, true);
        return;
    }

    // LiteGraph / Nodes 1.0: also remove the logical footprint but keep the
    // widget itself intact so workflow serialization continues to work.
    widget.computeSize = () => [0, -4];
    widget.computeLayoutSize = () => ({
        minWidth: 0,
        minHeight: 0,
        maxWidth: 0,
        maxHeight: 0,
    });

    // LiteGraph may recreate the textarea when the node leaves/re-enters the
    // viewport, so re-hide the actual legacy DOM element on every foreground
    // draw, exactly as Stem Mixer does for its state widget.
    const oldDrawForeground = node?.onDrawForeground;
    if (node) {
        node.onDrawForeground = function (ctx) {
            if (oldDrawForeground) oldDrawForeground.apply(this, arguments);
            const inputEl = widget.inputEl;
            if (inputEl) {
                if (inputEl.style.display !== "none") inputEl.style.display = "none";
                const parent = inputEl.parentElement;
                if (parent && parent.style.display !== "none") {
                    parent.style.display = "none";
                }
            }
        };
    }
}


function setNativeWidgetVisibility(node, widget, visible) {
    if (!widget) return;
    if (!Object.prototype.hasOwnProperty.call(widget, "__h3OriginalComputeSize")) {
        widget.__h3OriginalComputeSize = widget.computeSize;
        widget.__h3OriginalComputeLayoutSize = widget.computeLayoutSize;
    }

    const nodes2 = globalThis.LiteGraph?.vueNodesMode === true;
    widget.hidden = !visible;

    if (nodes2) {
        // Nodes 2.0 owns the visible native rows in Vue. The scoped CSS rule
        // handles the actual DOM-row removal when context widgets are inactive,
        // while widget.hidden keeps LiteGraph's canvas/widget layout in agreement.
        // Never replace computeSize/computeLayoutSize here: doing so makes the
        // LiteGraph label positions diverge from the Vue controls after a mode
        // change (resolution_mode text one row too low + a phantom gap).
        if (widget.__h3OriginalComputeSize !== undefined) widget.computeSize = widget.__h3OriginalComputeSize;
        else delete widget.computeSize;
        if (widget.__h3OriginalComputeLayoutSize !== undefined) widget.computeLayoutSize = widget.__h3OriginalComputeLayoutSize;
        else delete widget.computeLayoutSize;
        node?.graph?.setDirtyCanvas(true, true);
        return;
    }

    // Legacy LiteGraph still needs the historical zero-footprint sizing plus
    // direct DOM hiding because there is no Vue row for the CSS rule to remove.
    if (visible) {
        if (widget.__h3OriginalComputeSize !== undefined) widget.computeSize = widget.__h3OriginalComputeSize;
        else delete widget.computeSize;
        if (widget.__h3OriginalComputeLayoutSize !== undefined) widget.computeLayoutSize = widget.__h3OriginalComputeLayoutSize;
        else delete widget.computeLayoutSize;
        const inputEl = widget.inputEl;
        if (inputEl) {
            inputEl.style.display = "";
            if (inputEl.parentElement) inputEl.parentElement.style.display = "";
        }
    } else {
        widget.computeSize = () => [0, -4];
        widget.computeLayoutSize = () => ({
            minWidth: 0,
            minHeight: 0,
            maxWidth: 0,
            maxHeight: 0,
        });
        const inputEl = widget.inputEl;
        if (inputEl) {
            inputEl.style.display = "none";
            if (inputEl.parentElement) inputEl.parentElement.style.display = "none";
        }
    }
    node?.graph?.setDirtyCanvas(true, true);
}

function syncModeSpecificNativeWidgets(node, runtime) {
    // Context lengths only affect causal Ref2VA Motion Context. They stay hidden
    // in FL2VA and in independent Ref2VA, while their saved values are preserved.
    const causalRef2va = String(runtime?.state?.generation_mode || "ref2va") === "ref2va"
        && runtime?.state?.motion_context !== false;

    // Nodes 2.0 does not react to a late mutation of the LiteGraph widget's
    // hidden flag because its native rows are rendered from a separate Vue-side
    // widget store. Publish the same state on our per-node DOM root; the scoped
    // CSS above then removes exactly the two native context rows for this node.
    // Legacy keeps using setNativeWidgetVisibility() below unchanged.
    const sourceLocked = Boolean(activeContinueVideoDescriptor(runtime));
    if (runtime?.root) {
        runtime.root.dataset.h3HideContextWidgets = causalRef2va ? "0" : "1";
        runtime.root.dataset.h3HideResolutionWidgets = sourceLocked ? "1" : "0";
    }

    setNativeWidgetVisibility(node, runtime?.contextLengthWidget, causalRef2va);
    setNativeWidgetVisibility(node, runtime?.audioContextLengthWidget, causalRef2va);
    for (const name of ["resolution_mode", "megapixels", "width", "height"]) {
        setNativeWidgetVisibility(node, getWidget(node, name), !sourceLocked);
    }
}

function domWidgetRenderMode(element) {
    // ComfyUI exposes the renderer state on LiteGraph.vueNodesMode. Use that
    // as the authority, but wait while the DOM widget is being re-parented so
    // we never apply Legacy sizing with a stale Vue last_y (or vice versa).
    const LG = globalThis.LiteGraph;
    const hasModeFlag = typeof LG?.vueNodesMode === "boolean";
    if (!element?.isConnected) return "pending";

    const insideVueRow = Boolean(element.closest?.(".lg-node-widget"));
    if (hasModeFlag) {
        if (LG.vueNodesMode && !insideVueRow) return "pending";
        if (!LG.vueNodesMode && insideVueRow) return "pending";
        return LG.vueNodesMode ? "nodes2" : "legacy";
    }

    // Older frontends may not expose vueNodesMode; fall back to the wrapper.
    return insideVueRow ? "nodes2" : "legacy";
}


function setLegacyExtenderWidgetFullWidth(runtime, enabled) {
    const widget = runtime?.domWidget;
    if (!widget) return;

    if (enabled) {
        if (runtime.legacyWidthPinInstalled) return;
        try {
            runtime.legacyWidthOwnDescriptor = Object.getOwnPropertyDescriptor(widget, "width") || null;
            Object.defineProperty(widget, "width", {
                configurable: true,
                enumerable: runtime.legacyWidthOwnDescriptor?.enumerable ?? true,
                get: () => undefined,
                set: () => {},
            });
            runtime.legacyWidthPinInstalled = true;
        } catch (_) {
            // Best-effort workaround for the upstream Legacy DOM-widget width bug.
        }
        return;
    }

    if (!runtime.legacyWidthPinInstalled) return;
    try {
        const previous = runtime.legacyWidthOwnDescriptor;
        if (previous) Object.defineProperty(widget, "width", previous);
        else delete widget.width;
    } catch (_) {}
    runtime.legacyWidthPinInstalled = false;
    runtime.legacyWidthOwnDescriptor = null;
}

function obviouslyPoisonedHeight(height, minimumHeight) {
    const h = Number(height);
    if (!Number.isFinite(h) || h <= 0) return false;
    return h > Math.max(1800, Number(minimumHeight || 0) * 3);
}

function invalidateFrom(state, index) {
    for (let i = Math.max(0, index); i < state.clips.length; i++) {
        state.clips[i].validated = false;
    }
}

function currentResolutionFromWidgets(node) {
    const widthInput = node?.inputs?.find((input) => input?.name === "width");
    const heightInput = node?.inputs?.find((input) => input?.name === "height");
    if (widthInput?.link != null || heightInput?.link != null) return null;

    const width = Number(getWidget(node, "width")?.value || 0);
    const height = Number(getWidget(node, "height")?.value || 0);
    if (!(width > 0) || !(height > 0)) return null;
    return effectiveManualResolution(width, height);
}

function invalidateForResolutionChange(node, runtime) {
    if (!node || !runtime?.state) return false;
    const expected = runtime.expectedResolution;
    const current = currentResolutionFromWidgets(node);
    if (!expected || !current) return false;

    const expectedW = Number(expected.width || 0);
    const expectedH = Number(expected.height || 0);
    if (!(expectedW > 0) || !(expectedH > 0)) return false;
    if (current.width === expectedW && current.height === expectedH) return false;

    const hadValidated = runtime.state.clips.some((clip) => Boolean(clip?.validated));
    const hadCached = Number(runtime.cachedCount || 0) > 0;

    // Once the requested geometry differs from the cache/project geometry,
    // every latent in that chain is incompatible. Reflect that immediately in
    // the cards instead of waiting for the backend to discover it at Queue.
    for (const clip of runtime.state.clips) clip.validated = false;
    runtime.validatedCount = 0;
    runtime.cachedCount = 0;
    runtime.computedIndices = new Set();
    runtime.computedClipIds = new Set();
    runtime.checkpointActive = false;
    runtime.checkpointInterrupted = false;
    runtime.checkpointSnapshotCount = 0;
    runtime.resolutionInvalidated = true;
    runtime.statusText =
        `Resolution changed: ${expectedW}x${expectedH} → ${current.width}x${current.height} | ` +
        `clips invalidated; cache resets on next run`;

    if (hadValidated || hadCached) updateHidden(node, runtime);
    render(node, runtime);
    node.graph?.setDirtyCanvas(true, true);
    return hadValidated || hadCached;
}

function syncResolutionAndInvalidate(node, runtime) {
    syncResolutionMirror(node, runtime);
    invalidateForResolutionChange(node, runtime);
}


function advanceSeedAfterGenerate(clip) {
    const mode = String(clip?.seed_mode || "randomize");
    const max = Number.MAX_SAFE_INTEGER;
    const current = Math.max(0, Math.min(max, Math.trunc(Number(clip?.seed || 0))));

    if (mode === "randomize") {
        let next = randomSeed();
        // Extremely unlikely, but never leave the node cache-identical.
        if (next === current) next = (current + 1) % (max + 1);
        clip.seed = next;
    } else if (mode === "increment") {
        clip.seed = current >= max ? 0 : current + 1;
    } else if (mode === "decrement") {
        clip.seed = current <= 0 ? max : current - 1;
    }
    // fixed deliberately does nothing.
}

function cardStatus(node, runtime, clip, index) {
    const activeIndex = Number(runtime.activeClipIndex);
    const activePhase = String(runtime.activePhase || "");
    const runActive = ["preparing", "sampling", "refining", "complete"].includes(activePhase);

    if (activeIndex === index && runActive) {
        return "rendering";
    }

    const randomAccess = randomAccessMode(runtime.state);
    const cached = randomAccess
        ? runtime.cachedClipIds?.has(String(clip.id))
        : index < Number(runtime.cachedCount || 0);
    if (clip.validated && cached) return "validated";
    const computed = randomAccess
        ? runtime.computedClipIds?.has(String(clip.id))
        : runtime.computedIndices?.has(index);
    if (computed && cached) return "computed";

    // Ref2VA Motion OFF Full Batch follows the same live progression semantics
    // expected from the random-access batch UI: only the clip immediately before
    // the active one is the transient NEXT card. Do not derive NEXT from the
    // first unvalidated clip while the batch is running, otherwise it remains
    // stuck on Clip 1 for the entire run because Full Batch does not validate
    // cards as it progresses. Persisted COMPUTED/VALIDATED states above always
    // win, so a resumed interrupted checkpoint remains truthful.
    const ref2vaIndependentFullBatch =
        ref2vaIndependentMode(runtime.state)
        && String(getWidget(node, "run_mode")?.value || "clip_by_clip") === "full_batch";
    if (ref2vaIndependentFullBatch && runActive && activeIndex >= 0) {
        if (index === activeIndex - 1) return "current";
        if (cached) return "cached";
        return "future";
    }

    const firstOpen = runtime.state.clips.findIndex((c) => !c.validated);
    if (index === firstOpen) return cached ? "candidate" : "current";
    if (cached) return "cached";
    return "future";
}

function snapshotModeValidation(runtime, mode = null, motionContext = null) {
    if (!runtime?.state) return;
    if (!runtime.modeValidationState) runtime.modeValidationState = {};
    const key = mode == null
        ? validationStateKey(runtime.state)
        : validationStateKey(mode, motionContext ?? runtime.state?.motion_context);
    runtime.modeValidationState[key] = new Map(
        (runtime.state.clips || []).map((clip) => [String(clip.id), Boolean(clip.validated)])
    );
    if (!runtime.modeValidationOrder) runtime.modeValidationOrder = {};
    runtime.modeValidationOrder[key] = (runtime.state.clips || []).map((clip) => String(clip.id));
}

function restoreModeValidation(runtime, mode = null, motionContext = null) {
    const key = mode == null
        ? validationStateKey(runtime.state)
        : validationStateKey(mode, motionContext ?? runtime.state?.motion_context);
    const saved = runtime?.modeValidationState?.[key];
    if (!(saved instanceof Map)) return false;
    const causalRef2va = key === "ref2va_motion";
    if (causalRef2va) {
        const savedOrder = Array.isArray(runtime?.state?.causal_lineage) && runtime.state.causal_lineage.length
            ? runtime.state.causal_lineage.map(String)
            : (Array.isArray(runtime?.modeValidationOrder?.[key]) ? runtime.modeValidationOrder[key] : []);
        const currentOrder = (runtime.state?.clips || []).map((clip) => String(clip.id));
        let commonPrefix = 0;
        while (
            commonPrefix < savedOrder.length
            && commonPrefix < currentOrder.length
            && String(savedOrder[commonPrefix]) === String(currentOrder[commonPrefix])
        ) commonPrefix += 1;
        for (let i = 0; i < (runtime.state?.clips || []).length; i++) {
            const clip = runtime.state.clips[i];
            clip.validated = i < commonPrefix && Boolean(saved.get(String(clip.id)));
        }
    } else {
        for (const clip of runtime.state?.clips || []) {
            clip.validated = Boolean(saved.get(String(clip.id)));
        }
    }
    return true;
}

function seedModeValidationFromCurrent(runtime, mode, motionContext, clips = null) {
    if (!runtime?.state) return;
    if (!runtime.modeValidationState) runtime.modeValidationState = {};
    const key = validationStateKey(mode, motionContext);
    const sourceClips = Array.isArray(clips) ? clips : (runtime.state?.clips || []);
    runtime.modeValidationState[key] = new Map(
        sourceClips.map((clip) => [String(clip?.id || ""), Boolean(clip?.validated)])
    );
    if (!runtime.modeValidationOrder) runtime.modeValidationOrder = {};
    runtime.modeValidationOrder[key] = sourceClips.map((clip) => String(clip?.id || ""));
}

async function bootstrapRef2vaMotionToggleCache(node, runtime, nextMotionContext) {
    if (!node || !runtime?.state) return { ok: false, bootstrapped: false, found: false };
    if (String(runtime.state?.generation_mode || "ref2va") !== "ref2va") {
        return { ok: false, bootstrapped: false, found: false };
    }
    const body = {
        owner_id: String(node.id),
        generation_mode: "ref2va",
        source_motion_context: runtime.state?.motion_context !== false,
        target_motion_context: nextMotionContext !== false,
        clips: (runtime.state?.clips || []).map((clip) => ({
            id: String(clip?.id || ""),
            validated: Boolean(clip?.validated),
        })),
    };
    try {
        const response = await fetch(api.apiURL("/h3_extender/bootstrap_ref2va_motion_cache"), {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
        });
        const payload = await response.json().catch(() => ({}));
        if (!response.ok || !payload?.ok) {
            return { ok: false, bootstrapped: false, found: false, error: payload?.error || `Bootstrap failed (${response.status})` };
        }
        return payload;
    } catch (error) {
        return { ok: false, bootstrapped: false, found: false, error: String(error?.message || error) };
    }
}

function explicitGenerationModeFromStateJson(raw) {
    if (typeof raw !== "string" || !raw.trim()) return "";
    try {
        const parsed = JSON.parse(raw);
        if (!parsed || Array.isArray(parsed) || typeof parsed !== "object") return "";
        if (!Object.prototype.hasOwnProperty.call(parsed, "generation_mode")) return "";
        const mode = String(parsed.generation_mode || "").toLowerCase();
        return mode === "fl2va" || mode === "ref2va" ? mode : "";
    } catch (_) {
        return "";
    }
}

function explicitMotionContextFromStateJson(raw) {
    if (typeof raw !== "string" || !raw.trim()) return null;
    try {
        const parsed = JSON.parse(raw);
        if (!parsed || Array.isArray(parsed) || typeof parsed !== "object") return null;
        if (!Object.prototype.hasOwnProperty.call(parsed, "motion_context")) return null;
        return boolValue(parsed.motion_context, true);
    } catch (_) {
        return null;
    }
}

function persistentMotionContext(node, raw = "") {
    const explicit = explicitMotionContextFromStateJson(raw);
    if (explicit !== null) return explicit;
    return boolValue(getWidget(node, "motion_context")?.value, true);
}

function persistentGenerationMode(node, raw = "") {
    // Both sources below are native ComfyUI widgets and are therefore restored
    // by LGraphNode.configure(). clips_json is preferred for compatibility with
    // workflows saved before the trailing generation_mode combo existed.
    const explicit = explicitGenerationModeFromStateJson(raw);
    if (explicit) return explicit;
    const widgetMode = String(getWidget(node, "generation_mode")?.value || "").toLowerCase();
    return widgetMode === "fl2va" ? "fl2va" : "ref2va";
}

function captureNativeWorkflowState(node, runtime = null) {
    // Custom DOM buttons mutate hidden native widgets on `click`, but Nodes 2.0
    // captures normal UI edits on the preceding `mouseup`. Without an explicit
    // post-mutation capture, ChangeTracker.activeState can therefore lag one
    // interaction behind the canvas and a quick refresh can restore the old mode.
    if (runtime?.hydrating || isH3GraphConfiguring()) return false;
    try {
        const workflow = app?.extensionManager?.workflow?.activeWorkflow;
        const tracker = workflow?.changeTracker;
        if (!tracker) return false;
        if (typeof tracker.captureCanvasState === "function") {
            tracker.captureCanvasState();
            return true;
        }
        // Compatibility fallback for older frontends.
        if (typeof tracker.checkState === "function") {
            tracker.checkState();
            return true;
        }
    } catch (_) {}
    return false;
}

function notifyWorkflowChanged(node, runtime = null) {
    const graph = node?.graph || app.graph;
    // Never mark the graph changed while ComfyUI is hydrating/configuring this
    // node from an existing workflow. Doing so can make the frontend serialize
    // the temporary schema defaults before the saved widgets have finished
    // restoring; a second browser refresh would then load that poisoned snapshot.
    if (runtime?.hydrating || isH3GraphConfiguring()) {
        graph?.setDirtyCanvas?.(true, true);
        return;
    }
    // setDirtyCanvas() only repaints. graph.change() is the actual LiteGraph /
    // Nodes 2.0 mutation notification used for genuine custom-DOM edits.
    try { graph?.change?.(); } catch (_) {}
    graph?.setDirtyCanvas?.(true, true);
}

function updateHidden(node, runtime) {
    snapshotModeValidation(runtime);
    const raw = serializeState(runtime.state);
    runtime.jsonWidget.value = raw;
    if (runtime.generationModeWidget) {
        runtime.generationModeWidget.value = runtime.state?.generation_mode === "fl2va" ? "fl2va" : "ref2va";
    }
    if (runtime.motionContextWidget) {
        runtime.motionContextWidget.value = runtime.state?.motion_context !== false;
    }
    notifyWorkflowChanged(node, runtime);
}

function updateRefsHidden(node, runtime) {
    if (!runtime?.refsWidget) return;
    runtime.refsState.refs = normalizeRefsArray(runtime.refsState?.refs || []);
    runtime.refsWidget.value = serializeRefsState(runtime.refsState);
    notifyWorkflowChanged(node, runtime);
}

function handleReferenceChange(node, runtime, message = "Image references changed") {
    if (!node || !runtime?.state) return;

    // Reference edits are deliberately user-controlled. Do not infer any
    // Ref-to-Clip relationship and do not change validation automatically.
    updateRefsHidden(node, runtime);

    // Auto resolution still follows the active guide ref. If the ref edit changes
    // the effective geometry, the existing resolution safety rule necessarily
    // invalidates the whole latent chain; that is independent of ref semantics.
    syncResolutionAndInvalidate(node, runtime);

    if (!runtime.resolutionInvalidated) {
        runtime.statusText = `${message} | validations unchanged`;
        render(node, runtime);
    }
}

function openReferenceEditor(node, runtime, slotIndex, ref, target = null) {
    if (!ref?.id || !node || !runtime) return;
    const targetKind = String(target?.kind || "");
    const isFrame = Boolean(target && ["first", "last", "guide"].includes(targetKind));
    const isLocalPicture = Boolean(target && targetKind === "local_picture");
    const frameClipIndex = isFrame ? Number(target.clipIndex) : -1;
    const frameKind = isFrame ? targetKind : "";
    const frameGuideIndex = frameKind === "guide" ? Number(target?.guideIndex) : -1;
    const localClipIndex = isLocalPicture ? Number(target.clipIndex) : -1;
    const localSlot = isLocalPicture ? Number(target.slot) : -1;
    const frameKindLabel = frameKind === "first"
        ? "First frame"
        : frameKind === "last"
            ? "Last frame"
            : `Guide ${Number.isInteger(frameGuideIndex) && frameGuideIndex >= 0 ? frameGuideIndex + 1 : 1}`;
    const frameLabel = isFrame
        ? `Clip ${frameClipIndex + 1} ${frameKindLabel}`
        : isLocalPicture
            ? `Clip ${localClipIndex + 1} Picture ${localSlot}`
            : `Ref ${slotIndex + 1}`;
    const defaultName = isFrame
        ? (frameKind === "guide"
            ? `clip_${frameClipIndex + 1}_guide_${Math.max(0, frameGuideIndex) + 1}.png`
            : `clip_${frameClipIndex + 1}_${frameKind}.png`)
        : isLocalPicture
            ? `clip_${localClipIndex + 1}_picture_${localSlot}.png`
            : `ref_${slotIndex + 1}.png`;
    if (projectBusy(runtime) || runtime.refBusy || runtime.projectOperationBusy) {
        alert("Wait for the current clip generation to finish before editing a reference image.");
        return;
    }

    const overlay = document.createElement("div");
    overlay.style.position = "fixed";
    overlay.style.inset = "0";
    overlay.style.zIndex = "100000";
    overlay.style.background = "rgba(0,0,0,.86)";
    overlay.style.display = "flex";
    overlay.style.alignItems = "center";
    overlay.style.justifyContent = "center";
    overlay.style.padding = "24px";
    overlay.style.boxSizing = "border-box";

    const panel = document.createElement("div");
    panel.style.width = "min(1180px, 94vw)";
    panel.style.height = "min(820px, 92vh)";
    panel.style.minWidth = "0";
    panel.style.minHeight = "0";
    panel.style.display = "flex";
    panel.style.flexDirection = "column";
    panel.style.background = "#191919";
    panel.style.border = "1px solid rgba(255,255,255,.18)";
    panel.style.borderRadius = "10px";
    panel.style.boxShadow = "0 18px 60px rgba(0,0,0,.65)";
    panel.style.overflow = "hidden";
    overlay.appendChild(panel);

    const header = document.createElement("div");
    header.style.display = "flex";
    header.style.alignItems = "center";
    header.style.justifyContent = "space-between";
    header.style.gap = "12px";
    header.style.padding = "10px 12px";
    header.style.borderBottom = "1px solid rgba(255,255,255,.12)";

    const title = document.createElement("div");
    title.textContent = `Reference Editor — ${frameLabel}`;
    title.style.fontWeight = "650";
    title.style.fontSize = "13px";
    title.style.overflow = "hidden";
    title.style.textOverflow = "ellipsis";
    title.style.whiteSpace = "nowrap";
    title.title = ref.original_name || frameLabel;

    const closeButton = document.createElement("button");
    closeButton.textContent = "×";
    closeButton.title = "Close";
    closeButton.style.width = "28px";
    closeButton.style.minWidth = "28px";
    closeButton.style.height = "26px";
    closeButton.style.padding = "0";
    closeButton.style.fontSize = "18px";
    header.append(title, closeButton);
    panel.appendChild(header);

    const body = document.createElement("div");
    body.style.flex = "1 1 auto";
    body.style.minHeight = "0";
    body.style.minWidth = "0";
    body.style.display = "flex";
    body.style.gap = "0";
    panel.appendChild(body);

    const previewWrap = document.createElement("div");
    previewWrap.style.flex = "1 1 auto";
    previewWrap.style.minWidth = "0";
    previewWrap.style.minHeight = "0";
    previewWrap.style.display = "flex";
    previewWrap.style.alignItems = "center";
    previewWrap.style.justifyContent = "center";
    previewWrap.style.padding = "14px";
    previewWrap.style.boxSizing = "border-box";
    previewWrap.style.background = "#0f0f0f";

    const image = document.createElement("img");
    const sourceRef = { ...ref, id: ref.source_id || ref.id };
    image.src = refImageUrl(sourceRef);
    image.alt = ref.original_name || "Reference image";
    image.style.maxWidth = "100%";
    image.style.maxHeight = "100%";
    image.style.objectFit = "contain";
    image.style.borderRadius = "6px";
    image.style.boxShadow = "0 8px 30px rgba(0,0,0,.45)";
    image.draggable = false;
    previewWrap.appendChild(image);
    body.appendChild(previewWrap);

    const controls = document.createElement("div");
    controls.style.flex = "0 0 235px";
    controls.style.width = "235px";
    controls.style.boxSizing = "border-box";
    controls.style.padding = "14px";
    controls.style.borderLeft = "1px solid rgba(255,255,255,.12)";
    controls.style.display = "flex";
    controls.style.flexDirection = "column";
    controls.style.gap = "12px";
    controls.style.overflowY = "auto";
    body.appendChild(controls);

    const makeControl = (labelText) => {
        const wrap = document.createElement("div");
        wrap.style.display = "block";
        wrap.style.fontSize = "11px";
        wrap.style.fontWeight = "600";

        const headerRow = document.createElement("div");
        headerRow.style.display = "flex";
        headerRow.style.alignItems = "center";
        headerRow.style.justifyContent = "space-between";
        headerRow.style.gap = "8px";
        headerRow.style.marginBottom = "4px";

        const label = document.createElement("div");
        label.textContent = labelText;

        const number = document.createElement("input");
        number.type = "number";
        number.min = "0";
        number.max = "200";
        number.step = "1";
        number.value = "100";
        number.style.width = "58px";
        number.style.boxSizing = "border-box";
        number.style.padding = "3px 5px";
        number.style.borderRadius = "5px";
        number.style.border = "1px solid rgba(255,255,255,.18)";
        number.style.background = "rgba(0,0,0,.28)";
        number.style.color = "inherit";
        number.style.textAlign = "right";

        const slider = document.createElement("input");
        slider.type = "range";
        slider.min = "0";
        slider.max = "200";
        slider.step = "1";
        slider.value = "100";
        slider.style.width = "100%";
        slider.style.margin = "0";
        slider.style.padding = "0";
        slider.style.boxSizing = "border-box";
        slider.title = `${labelText}: 100`;

        headerRow.append(label, number);
        wrap.append(headerRow, slider);
        controls.appendChild(wrap);
        return { slider, number, labelText };
    };

    const saturation = makeControl("Saturation (%)");
    const contrast = makeControl("Contrast (%)");
    const brightness = makeControl("Brightness (%)");

    const help = document.createElement("div");
    help.textContent = "100 = original image. Edits are always calculated from the initially loaded reference, so Reset truly restores the original pixels.";
    help.style.fontSize = "10px";
    help.style.lineHeight = "1.35";
    help.style.opacity = ".66";
    controls.appendChild(help);

    const spacer = document.createElement("div");
    spacer.style.flex = "1 1 auto";
    controls.appendChild(spacer);

    const buttons = document.createElement("div");
    buttons.style.display = "grid";
    buttons.style.gridTemplateColumns = "1fr 1fr";
    buttons.style.gap = "7px";

    const reset = document.createElement("button");
    reset.textContent = "Reset";
    const cancel = document.createElement("button");
    cancel.textContent = "Cancel";
    const apply = document.createElement("button");
    apply.textContent = "Apply";
    apply.style.gridColumn = "1 / -1";
    apply.style.fontWeight = "650";
    buttons.append(reset, cancel, apply);
    controls.appendChild(buttons);

    const numericValue = (control) => {
        const value = Number(control.slider.value);
        if (!Number.isFinite(value)) return 100;
        return Math.min(200, Math.max(0, value));
    };

    const setControlValue = (control, value) => {
        const parsed = Number(value);
        const clamped = Number.isFinite(parsed) ? Math.min(200, Math.max(0, parsed)) : 100;
        const text = String(Math.round(clamped));
        control.slider.value = text;
        control.number.value = text;
        control.slider.title = `${control.labelText}: ${text}`;
    };

    setControlValue(saturation, ref.saturation ?? 100);
    setControlValue(contrast, ref.contrast ?? 100);
    setControlValue(brightness, ref.brightness ?? 100);

    const updatePreview = () => {
        const b = numericValue(brightness);
        const c = numericValue(contrast);
        const sat = numericValue(saturation);
        image.style.filter = `brightness(${b}%) contrast(${c}%) saturate(${sat}%)`;
    };
    for (const control of [saturation, contrast, brightness]) {
        control.slider.addEventListener("input", () => {
            control.number.value = control.slider.value;
            control.slider.title = `${control.labelText}: ${control.slider.value}`;
            updatePreview();
        });
        control.number.addEventListener("input", () => {
            const value = Number(control.number.value);
            if (Number.isFinite(value)) {
                setControlValue(control, value);
                updatePreview();
            }
        });
        control.number.addEventListener("change", () => {
            setControlValue(control, control.number.value);
            updatePreview();
        });
    }
    updatePreview();

    let closed = false;
    const close = () => {
        if (closed) return;
        closed = true;
        window.removeEventListener("keydown", onKey);
        overlay.remove();
    };
    const onKey = (event) => {
        if (event.key === "Escape") close();
    };
    closeButton.addEventListener("click", close);
    cancel.addEventListener("click", close);
    // Treat this as an explicit dialog: clicking the dimmed background must
    // not close it while the user is managing several references. Finish with
    // the Validate button (or use the small × as a quick close).
    overlay.addEventListener("click", (event) => {
        if (event.target === overlay) {
            event.preventDefault();
            event.stopPropagation();
        }
    });
    panel.addEventListener("click", (event) => event.stopPropagation());
    window.addEventListener("keydown", onKey);

    reset.addEventListener("click", () => {
        setControlValue(saturation, 100);
        setControlValue(contrast, 100);
        setControlValue(brightness, 100);
        updatePreview();
    });

    apply.addEventListener("click", async () => {
        if (projectBusy(runtime) || runtime.refBusy || runtime.projectOperationBusy) {
            alert("Wait for the current clip generation to finish before editing a reference image.");
            return;
        }
        apply.disabled = true;
        reset.disabled = true;
        cancel.disabled = true;
        runtime.refBusy = true;
        runtime.statusText = `Applying ${frameLabel} adjustments…`;
        render(node, runtime);
        try {
            const response = await fetch(api.apiURL("/h3_extender/ref/edit"), {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    ref_id: ref.id,
                    source_id: ref.source_id || ref.id,
                    original_name: ref.original_name || defaultName,
                    saturation: numericValue(saturation),
                    contrast: numericValue(contrast),
                    brightness: numericValue(brightness),
                    external_signature: ref.external_signature || "",
                }),
            });
            const payload = await response.json().catch(() => ({}));
            if (!response.ok || !payload?.ok || !payload?.ref) {
                throw new Error(payload?.error || `Reference edit failed (${response.status}).`);
            }
            const newRef = normalizeRefDescriptor(payload.ref);
            if (!newRef) throw new Error("The backend returned invalid reference metadata.");

            let localItem = null;
            const current = isFrame
                ? (frameKind === "guide"
                    ? runtime.state?.clips?.[frameClipIndex]?.guides?.[frameGuideIndex]?.frame
                    : runtime.state?.clips?.[frameClipIndex]?.[`${frameKind}_frame`])
                : isLocalPicture
                    ? (() => {
                        const localClip = runtime.state?.clips?.[localClipIndex];
                        if (!localClip) return null;
                        localClip.local_refs = normalizeLocalRefs(localClip.local_refs);
                        localItem = localClip.local_refs.images.find((item) => Number(item.slot) === Number(localSlot)) || null;
                        return localItem?.ref || null;
                    })()
                    : runtime.refsState.refs[slotIndex];
            if (!current || String(current.id) !== String(ref.id)) {
                throw new Error(`${frameLabel} changed while the editor was open.`);
            }

            if (isFrame) {
                if (frameKind === "guide") {
                    const guide = runtime.state?.clips?.[frameClipIndex]?.guides?.[frameGuideIndex];
                    if (!guide) throw new Error(`${frameLabel} changed while the editor was open.`);
                    guide.frame = newRef;
                } else {
                    runtime.state.clips[frameClipIndex][`${frameKind}_frame`] = newRef;
                }
                updateHidden(node, runtime);
                captureNativeWorkflowState(node, runtime);
                runtime.statusText = sameRefContent(ref, newRef)
                    ? `${frameLabel} unchanged`
                    : `${frameLabel} adjusted | validations unchanged`;
                render(node, runtime);
            } else if (isLocalPicture) {
                if (!localItem) throw new Error(`${frameLabel} changed while the editor was open.`);
                const changed = !sameRefContent(ref, newRef);
                if (changed && !(await prepareLocalRefMutation(node, runtime, localClipIndex))) {
                    throw new Error(`${frameLabel} could not invalidate its clip cache.`);
                }
                // prepareLocalRefMutation may update runtime state while discarding a
                // COMPUTED checkpoint, so resolve the row once more before commit.
                const localClip = runtime.state?.clips?.[localClipIndex];
                if (!localClip) throw new Error(`${frameLabel} changed while the editor was open.`);
                localClip.local_refs = normalizeLocalRefs(localClip.local_refs);
                const commitItem = localClip.local_refs.images.find((item) => Number(item.slot) === Number(localSlot));
                if (!commitItem || String(commitItem.ref?.id || "") !== String(ref.id)) {
                    throw new Error(`${frameLabel} changed while the editor was open.`);
                }
                commitItem.ref = newRef;
                localClip.local_refs = normalizeLocalRefs(localClip.local_refs);
                updateHidden(node, runtime);
                captureNativeWorkflowState(node, runtime);
                runtime.statusText = changed
                    ? `${frameLabel} adjusted`
                    : `${frameLabel} unchanged`;
                render(node, runtime);
            } else {
                runtime.refsState.refs[slotIndex] = newRef;
                if (sameRefContent(ref, newRef)) {
                    updateRefsHidden(node, runtime);
                    runtime.statusText = `Ref ${slotIndex + 1} unchanged`;
                    render(node, runtime);
                } else {
                    handleReferenceChange(node, runtime, `Ref ${slotIndex + 1} adjusted`);
                }
            }
            close();
        } catch (error) {
            runtime.statusText = "Reference edit failed";
            render(node, runtime);
            alert(String(error?.message || error));
            apply.disabled = false;
            reset.disabled = false;
            cancel.disabled = false;
        } finally {
            runtime.refBusy = false;
            render(node, runtime);
        }
    });

    document.body.appendChild(overlay);
}

function hasSystemFileDragPayload(event) {
    const transfer = event?.dataTransfer;
    if (!transfer) return false;

    // During dragover Firefox/Windows may intentionally keep dataTransfer.files
    // empty until the actual drop. The Files type is the reliable signal that
    // an operating-system file drag is crossing this slot.
    const types = Array.from(transfer.types || []);
    return types.includes("Files");
}

function singleSystemImageFileFromDropEvent(event) {
    const transfer = event?.dataTransfer;
    if (!transfer) return null;

    const files = Array.from(transfer.files || []);
    if (files.length !== 1) return null;

    // External file drags expose the native Files payload. Internal ComfyUI
    // drags are deliberately unsupported here; they use their own payloads.
    const types = Array.from(transfer.types || []);
    if (types.length && !types.includes("Files")) return null;

    const items = Array.from(transfer.items || []);
    if (items.length && (items.length !== 1 || String(items[0]?.kind || "") !== "file")) return null;

    const file = files[0];
    const mime = String(file?.type || "").toLowerCase();
    const name = String(file?.name || "");
    if (!mime.startsWith("image/") && !/\.(png|jpe?g|webp|bmp|tiff?)$/i.test(name)) return null;

    return file;
}

async function uploadReference(node, runtime, slotIndex, file) {
    if (!node || !runtime || !file) return false;
    if (projectBusy(runtime)) {
        alert("Wait for the current clip generation to finish before changing a reference image.");
        return false;
    }
    const logicalSlot = Number(slotIndex) + 1;
    if (localSlotReservations(runtime, "picture").has(logicalSlot)) {
        alert(`Picture ${logicalSlot} is reserved by a clip-local reference. Remove the local reference first.`);
        render(node, runtime);
        return false;
    }

    runtime.refBusy = true;
    runtime.statusText = `Loading Ref ${slotIndex + 1}: ${file.name}…`;
    render(node, runtime);
    try {
        const form = new FormData();
        form.append("ref_file", file, file.name);
        const response = await fetch(api.apiURL("/h3_extender/ref/upload"), {
            method: "POST",
            body: form,
        });
        const payload = await response.json().catch(() => ({}));
        if (!response.ok || !payload?.ok || !payload?.ref) {
            throw new Error(payload?.error || `Reference upload failed (${response.status}).`);
        }

        const newRef = normalizeRefDescriptor(payload.ref);
        if (!newRef) throw new Error("The backend returned invalid reference metadata.");
        const previous = runtime.refsState.refs[slotIndex];
        if (sameRefContent(previous, newRef)) {
            runtime.refsState.refs[slotIndex] = newRef;
            updateRefsHidden(node, runtime);
            runtime.statusText = `Ref ${slotIndex + 1} unchanged`;
            render(node, runtime);
            return true;
        }

        runtime.refsState.refs[slotIndex] = newRef;
        handleReferenceChange(node, runtime, `Ref ${slotIndex + 1} loaded`);
        return true;
    } catch (error) {
        runtime.statusText = "Reference load failed";
        render(node, runtime);
        alert(String(error?.message || error));
        return false;
    } finally {
        runtime.refBusy = false;
        render(node, runtime);
    }
}

async function uploadLocalPicture(node, runtime, clipIndex, file) {
    const clip = runtime?.state?.clips?.[clipIndex];
    if (!clip || !file) return false;
    const slot = firstFreeLocalSlot(node, runtime, clip, "picture");
    if (slot === null) {
        alert("No free Picture slot remains for this clip (global + local maximum is 9).");
        return false;
    }
    runtime.refBusy = true;
    runtime.statusText = `Loading local Picture ${slot} for Clip ${clipIndex + 1}…`;
    render(node, runtime);
    try {
        const form = new FormData();
        form.append("ref_file", file, file.name);
        const response = await fetch(api.apiURL("/h3_extender/ref/upload"), { method: "POST", body: form });
        const payload = await response.json().catch(() => ({}));
        if (!response.ok || !payload?.ok || !payload?.ref) {
            throw new Error(payload?.error || `Local picture upload failed (${response.status}).`);
        }
        const ref = normalizeRefDescriptor(payload.ref);
        if (!ref) throw new Error("Backend returned invalid local picture metadata.");
        if (!(await prepareLocalRefMutation(node, runtime, clipIndex))) return false;
        clip.local_refs = normalizeLocalRefs(clip.local_refs);
        clip.local_refs.images.push({ slot, ref });
        clip.local_refs = normalizeLocalRefs(clip.local_refs);
        updateHidden(node, runtime);
        captureNativeWorkflowState(node, runtime);
        syncDynamicAVReferenceInputs(node, runtime);
        runtime.statusText = `Clip ${clipIndex + 1}: local Picture ${slot} loaded`;
        return true;
    } catch (error) {
        runtime.statusText = "Local picture load failed";
        alert(String(error?.message || error));
        return false;
    } finally {
        runtime.refBusy = false;
        render(node, runtime);
    }
}

function formatClip0Duration(seconds) {
    const value = Math.max(0, Number(seconds || 0));
    const total = Math.floor(value);
    const hours = Math.floor(total / 3600);
    const minutes = Math.floor((total % 3600) / 60);
    const secs = total % 60;
    const ms = Math.round((value - total) * 10);
    if (hours > 0) return `${hours}:${String(minutes).padStart(2, "0")}:${String(secs).padStart(2, "0")}.${ms}`;
    return `${minutes}:${String(secs).padStart(2, "0")}.${ms}`;
}

function resetClip0RuntimeState(node, runtime, sourceVideo, message) {
    for (const clip of runtime?.state?.clips || []) clip.validated = false;
    runtime.cachedClipIds = new Set();
    runtime.validatedClipIds = new Set();
    runtime.computedIndices = new Set();
    runtime.computedClipIds = new Set();
    runtime.cachedCount = 0;
    runtime.validatedCount = 0;
    runtime.checkpointActive = false;
    runtime.checkpointInterrupted = false;
    runtime.checkpointSnapshotCount = 0;
    runtime.cacheStateRestored = true;
    runtime.resolutionInvalidated = false;
    const sourceWorking = sourceVideo ? continueVideoWorkingResolution(runtime, sourceVideo) : null;
    runtime.expectedResolution = sourceWorking?.compatible
        ? { width: Number(sourceWorking.width), height: Number(sourceWorking.height) }
        : null;
    runtime.resolvedWidth = sourceWorking?.compatible ? Number(sourceWorking.width) : 0;
    runtime.resolvedHeight = sourceWorking?.compatible ? Number(sourceWorking.height) : 0;
    runtime.resolutionGuide = sourceVideo ? "clip_0" : "";
    runtime.guideSourceWidth = sourceVideo ? Number(sourceVideo.width) : 0;
    runtime.guideSourceHeight = sourceVideo ? Number(sourceVideo.height) : 0;
    runtime.resolutionFallback = false;
    runtime.resolutionMirrorActive = Boolean(sourceVideo);
    runtime.state.load_token = `${Date.now().toString(36)}_${randomSeed().toString(36)}`;
    runtime.statusText = String(message || "Clip 0 changed | generated chain invalidated");
    updateHidden(node, runtime);
    captureNativeWorkflowState(node, runtime);
    syncModeSpecificNativeWidgets(node, runtime);
    syncResolutionMirror(node, runtime);
    render(node, runtime);
    syncDomHeight(node, runtime, false);
    node.graph?.setDirtyCanvas(true, true);
    window.dispatchEvent(new CustomEvent("h3-extender-source-changed", {
        detail: { owner_id: String(node?.id ?? "") },
    }));
}

async function resetContinueVideoCache(node, runtime) {
    const response = await fetch(api.apiURL("/h3_extender/continue_video/reset_cache"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ owner_id: String(node?.id ?? "") }),
    });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok || !payload?.ok) {
        throw new Error(payload?.error || `Clip 0 cache reset failed (${response.status}).`);
    }
    return payload;
}

async function clearContinueVideoAfterDisconnect(node, runtime) {
    if (!node || !runtime || !activeContinueVideoDescriptor(runtime)) return;
    if (projectBusy(runtime) || runtime.projectOperationBusy) {
        runtime.statusText = "continue_existing_video disconnected; queue again after the current operation finishes";
        render(node, runtime);
        return;
    }
    try {
        await resetContinueVideoCache(node, runtime);
    } catch (error) {
        console.warn("[MiniMax H3 Extender] Failed to reset Clip 0 cache after VIDEO disconnect", error);
    }
    runtime.state.continue_existing_video = null;
    runtime.continueVideoPreviewMeta = null;
    runtime.continueVideoProbeKey = "";
    runtime.continueVideoProbeEpoch = Number(runtime.continueVideoProbeEpoch || 0) + 1;
    resetClip0RuntimeState(node, runtime, null, "Clip 0 disconnected | generated chain invalidated");
}

function graphNodeById(graph, nodeId) {
    if (!graph || nodeId === null || nodeId === undefined) return null;
    try {
        if (typeof graph.getNodeById === "function") {
            const found = graph.getNodeById(nodeId);
            if (found) return found;
        }
    } catch (_) {}
    for (const candidate of graph._nodes || []) {
        if (String(candidate?.id) === String(nodeId)) return candidate;
    }
    return null;
}

function continueVideoUpstreamSelection(node) {
    const entry = findInputEntry(node, "continue_existing_video");
    if (!entry || !inputConnected(entry.input)) return null;

    const link = inputLinkAtSlot(node, entry.slot, graphIncomingLinksBySlot(node));
    if (!link) return { supported: false, key: "connected:no-link", file: "" };
    const originId = link.origin_id ?? link.originId;
    const sourceNode = graphNodeById(node.graph, originId);
    if (!sourceNode) return { supported: false, key: `connected:${String(originId ?? "unknown")}`, file: "" };

    const sourceType = String(sourceNode.comfyClass || sourceNode.type || "");
    const fileWidget = (sourceNode.widgets || []).find((widget) =>
        String(widget?.name || "") === "file" || String(widget?.name || "") === "video"
    );
    const file = String(fileWidget?.value || "").trim();
    const supported = sourceType === "LoadVideo" && Boolean(file);
    return {
        supported,
        sourceType,
        file,
        key: `${String(originId ?? "unknown")}:${sourceType}:${file}`,
    };
}

function clip0ReferenceTargetSlots(runtime) {
    const reserved = localSlotReservations(runtime, "picture");
    const refs = normalizeRefsArray(runtime?.refsState?.refs || []);
    const slots = [];
    for (let index = 0; index < MAX_IMAGE_REFS; index++) {
        const logicalSlot = index + 1;
        if (reserved.has(logicalSlot)) continue;
        slots.push({ index, ref: refs[index] || null });
    }
    return slots;
}

function continueVideoFramePickerUrl(node, runtime) {
    const selection = continueVideoUpstreamSelection(node);
    if (selection?.supported && selection.file) {
        const params = new URLSearchParams();
        params.set("file", selection.file);
        return api.apiURL("/h3_extender/continue_video/source?" + params.toString());
    }
    const persisted = continueVideoDescriptor(runtime?.state);
    return persisted ? localMediaPreviewUrl(persisted) : "";
}

function canvasPngBlob(canvas) {
    return new Promise((resolve, reject) => {
        canvas.toBlob((blob) => {
            if (blob) resolve(blob);
            else reject(new Error("Could not capture the selected Clip 0 frame."));
        }, "image/png");
    });
}

function openClip0ReferencePicker(node, runtime) {
    const source = activeContinueVideoDescriptor(runtime);
    if (!node || !runtime || !source) return;
    if (projectBusy(runtime) || runtime.refBusy || runtime.projectOperationBusy) {
        alert("Wait for the current operation to finish before choosing a Clip 0 reference frame.");
        return;
    }

    const targets = clip0ReferenceTargetSlots(runtime);
    if (!targets.length) {
        alert("All Picture slots are reserved by clip-local references. Free a Picture slot before choosing a Clip 0 reference frame.");
        return;
    }
    const playerUrl = continueVideoFramePickerUrl(node, runtime);
    if (!playerUrl) {
        alert("Clip 0 source video is not available to the frame picker yet.");
        return;
    }

    const overlay = document.createElement("div");
    overlay.style.position = "fixed";
    overlay.style.inset = "0";
    overlay.style.zIndex = "100000";
    overlay.style.background = "rgba(0,0,0,.88)";
    overlay.style.display = "flex";
    overlay.style.alignItems = "center";
    overlay.style.justifyContent = "center";
    overlay.style.padding = "24px";
    overlay.style.boxSizing = "border-box";

    const panel = document.createElement("div");
    panel.style.width = "min(1180px, 95vw)";
    panel.style.height = "min(820px, 92vh)";
    panel.style.display = "flex";
    panel.style.flexDirection = "column";
    panel.style.background = "#171717";
    panel.style.border = "1px solid rgba(255,255,255,.18)";
    panel.style.borderRadius = "10px";
    panel.style.boxShadow = "0 18px 60px rgba(0,0,0,.68)";
    panel.style.overflow = "hidden";
    overlay.appendChild(panel);

    const header = document.createElement("div");
    header.style.display = "flex";
    header.style.alignItems = "center";
    header.style.gap = "10px";
    header.style.padding = "10px 12px";
    header.style.borderBottom = "1px solid rgba(255,255,255,.12)";
    const title = document.createElement("strong");
    title.textContent = "Clip 0 — Choose Reference Frame";
    title.style.flex = "1 1 auto";
    const closeButton = document.createElement("button");
    closeButton.textContent = "×";
    closeButton.title = "Close";
    closeButton.style.width = "28px";
    closeButton.style.minWidth = "28px";
    closeButton.style.height = "26px";
    closeButton.style.padding = "0";
    closeButton.style.fontSize = "18px";
    header.append(title, closeButton);
    panel.appendChild(header);

    const body = document.createElement("div");
    body.style.flex = "1 1 auto";
    body.style.minHeight = "0";
    body.style.display = "flex";
    body.style.flexDirection = "column";
    body.style.padding = "12px";
    body.style.gap = "10px";
    panel.appendChild(body);

    const videoWrap = document.createElement("div");
    videoWrap.style.flex = "1 1 auto";
    videoWrap.style.minHeight = "0";
    videoWrap.style.display = "flex";
    videoWrap.style.alignItems = "center";
    videoWrap.style.justifyContent = "center";
    videoWrap.style.background = "#090909";
    videoWrap.style.borderRadius = "7px";
    videoWrap.style.overflow = "hidden";
    const video = document.createElement("video");
    video.src = playerUrl;
    video.controls = true;
    video.preload = "metadata";
    video.playsInline = true;
    video.style.width = "100%";
    video.style.height = "100%";
    video.style.objectFit = "contain";
    videoWrap.appendChild(video);
    body.appendChild(videoWrap);

    const infoRow = document.createElement("div");
    infoRow.style.display = "flex";
    infoRow.style.alignItems = "center";
    infoRow.style.gap = "8px";
    infoRow.style.fontSize = "11px";
    const timeLabel = document.createElement("span");
    timeLabel.style.opacity = ".75";
    timeLabel.style.minWidth = "155px";
    const backFrame = document.createElement("button");
    backFrame.textContent = "−1 frame";
    const nextFrame = document.createElement("button");
    nextFrame.textContent = "+1 frame";
    infoRow.append(timeLabel, backFrame, nextFrame);
    body.appendChild(infoRow);

    const controls = document.createElement("div");
    controls.style.display = "flex";
    controls.style.alignItems = "center";
    controls.style.gap = "8px";
    controls.style.paddingTop = "8px";
    controls.style.borderTop = "1px solid rgba(255,255,255,.12)";
    const targetLabel = document.createElement("span");
    targetLabel.textContent = "Target";
    targetLabel.style.fontSize = "11px";
    targetLabel.style.opacity = ".72";
    const select = document.createElement("select");
    select.style.minWidth = "220px";
    const defaultTarget = targets.find((item) => !item.ref) || targets[0];
    for (const item of targets) {
        const option = document.createElement("option");
        option.value = String(item.index);
        option.selected = item.index === defaultTarget.index;
        option.textContent = item.ref
            ? `Ref ${item.index + 1} (<Picture ${item.index + 1}>) — replace ${item.ref.original_name || "current image"}`
            : `Ref ${item.index + 1} (<Picture ${item.index + 1}>) — empty`;
        select.appendChild(option);
    }
    const spacer = document.createElement("div");
    spacer.style.flex = "1 1 auto";
    const useButton = document.createElement("button");
    useButton.style.fontWeight = "650";
    controls.append(targetLabel, select, spacer, useButton);
    body.appendChild(controls);

    const refreshUseLabel = () => {
        const index = Math.max(0, Math.trunc(Number(select.value) || 0));
        useButton.textContent = `Use frame as Ref ${index + 1}`;
        useButton.title = `The captured frame becomes the normal canonical <Picture ${index + 1}> reference.`;
    };
    refreshUseLabel();
    select.addEventListener("change", refreshUseLabel);

    const refreshTime = () => {
        const current = Math.max(0, Number(video.currentTime || 0));
        const duration = Number.isFinite(video.duration) ? Math.max(0, Number(video.duration)) : Number(source.duration || 0);
        const fps = Number(source.fps || 0) > 0 ? Number(source.fps) : 24;
        const frame = Math.max(0, Math.round(current * fps));
        timeLabel.textContent = `${formatClip0Duration(current)} / ${formatClip0Duration(duration)} • frame ~${frame}`;
    };
    const stepFrame = (direction) => {
        const fps = Number(source.fps || 0) > 0 ? Number(source.fps) : 24;
        const duration = Number.isFinite(video.duration) ? Math.max(0, Number(video.duration)) : Number(source.duration || 0);
        const next = Math.max(0, Math.min(duration || Number.MAX_SAFE_INTEGER, Number(video.currentTime || 0) + (Number(direction) / fps)));
        video.pause();
        video.currentTime = next;
    };
    backFrame.addEventListener("click", () => stepFrame(-1));
    nextFrame.addEventListener("click", () => stepFrame(1));
    video.addEventListener("loadedmetadata", refreshTime);
    video.addEventListener("timeupdate", refreshTime);
    video.addEventListener("seeked", refreshTime);

    let closed = false;
    const close = () => {
        if (closed) return;
        closed = true;
        try {
            video.pause();
            video.removeAttribute("src");
            video.load();
        } catch (_) {}
        overlay.remove();
    };
    closeButton.addEventListener("click", close);
    overlay.addEventListener("click", (event) => {
        if (event.target === overlay) close();
    });

    useButton.addEventListener("click", async () => {
        const slotIndex = Math.max(0, Math.min(MAX_IMAGE_REFS - 1, Math.trunc(Number(select.value) || 0)));
        if (!Number(video.videoWidth || 0) || !Number(video.videoHeight || 0) || Number(video.readyState || 0) < 2) {
            alert("Seek to a decoded video frame before using it as a reference.");
            return;
        }
        useButton.disabled = true;
        select.disabled = true;
        backFrame.disabled = true;
        nextFrame.disabled = true;
        try {
            const canvas = document.createElement("canvas");
            canvas.width = Math.max(1, Math.trunc(Number(video.videoWidth)));
            canvas.height = Math.max(1, Math.trunc(Number(video.videoHeight)));
            const ctx = canvas.getContext("2d", { alpha: false });
            if (!ctx) throw new Error("Canvas capture is unavailable in this browser.");
            ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
            const blob = await canvasPngBlob(canvas);
            const timestampMs = Math.max(0, Math.round(Number(video.currentTime || 0) * 1000));
            const file = new File([blob], `clip0_ref_${String(timestampMs).padStart(8, "0")}ms.png`, { type: "image/png" });
            const ok = await uploadReference(node, runtime, slotIndex, file);
            if (!ok) return;
            runtime.statusText = `Clip 0 frame ${formatClip0Duration(video.currentTime)} loaded as Ref ${slotIndex + 1} (<Picture ${slotIndex + 1}>)`;
            render(node, runtime);
            close();
        } catch (error) {
            runtime.statusText = "Clip 0 reference capture failed";
            render(node, runtime);
            alert(String(error?.message || error));
        } finally {
            if (!closed) {
                useButton.disabled = false;
                select.disabled = false;
                backFrame.disabled = false;
                nextFrame.disabled = false;
            }
        }
    });

    document.body.appendChild(overlay);
    video.load();
}

function sameContinueVideoPreviewMetadata(a, b) {
    const left = normalizeMediaDescriptor(a, "video");
    const right = normalizeMediaDescriptor(b, "video");
    if (!left || !right) return false;
    const close = (x, y, tolerance = 1e-3) => Math.abs(Number(x || 0) - Number(y || 0)) <= tolerance;
    return (
        String(left.original_name || "") === String(right.original_name || "")
        && Number(left.size_bytes || 0) === Number(right.size_bytes || 0)
        && Number(left.width || 0) === Number(right.width || 0)
        && Number(left.height || 0) === Number(right.height || 0)
        && close(left.fps, right.fps)
        && close(left.duration, right.duration, 0.02)
        && Boolean(left.has_audio) === Boolean(right.has_audio)
    );
}

async function probeConnectedContinueVideo(node, runtime) {
    if (!node || !runtime) return;
    const selection = continueVideoUpstreamSelection(node);
    if (!selection) return;

    if (!selection.supported) {
        runtime.continueVideoProbeKey = selection.key || "";
        runtime.continueVideoPreviewMeta = null;
        if (!continueVideoDescriptor(runtime.state)) {
            runtime.statusText = selection.sourceType && selection.sourceType !== "LoadVideo"
                ? "Clip 0 metadata appears after Queue for non-native VIDEO sources"
                : "Select a file in native Load Video to inspect Clip 0";
            render(node, runtime);
        }
        return;
    }

    if (
        runtime.continueVideoProbeKey === selection.key
        && runtime.continueVideoPreviewMeta
        && !runtime.continueVideoProbeBusy
    ) return;

    const epoch = Number(runtime.continueVideoProbeEpoch || 0) + 1;
    runtime.continueVideoProbeEpoch = epoch;
    runtime.continueVideoProbeBusy = true;
    runtime.statusText = "Reading Clip 0 metadata…";
    render(node, runtime);

    try {
        const response = await fetch(api.apiURL("/h3_extender/continue_video/probe"), {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ file: selection.file }),
        });
        const payload = await response.json().catch(() => ({}));
        if (!response.ok || !payload?.ok) {
            throw new Error(payload?.error || `Clip 0 metadata probe failed (${response.status}).`);
        }

        if (epoch !== Number(runtime.continueVideoProbeEpoch || 0)) return;
        const latest = continueVideoUpstreamSelection(node);
        if (!latest || latest.key !== selection.key) return;

        const preview = normalizeMediaDescriptor(payload.video, "video");
        if (!preview) throw new Error("Clip 0 metadata probe returned an invalid video descriptor.");

        const persisted = continueVideoDescriptor(runtime.state);
        const sameSource = persisted && sameContinueVideoPreviewMetadata(persisted, preview);
        runtime.continueVideoPreviewMeta = preview;
        runtime.continueVideoProbeKey = selection.key;

        if (!sameSource) {
            // The probe is display-only. Never serialize its synthetic id into
            // clips_json; the real descriptor is written only after Queue when
            // ComfyUI provides the actual VIDEO object to the backend.
            runtime.state.continue_existing_video = null;
            try {
                await resetContinueVideoCache(node, runtime);
            } catch (error) {
                console.warn("[MiniMax H3 Extender] Failed to reset Clip 0 cache after VIDEO connect/change", error);
            }
            resetClip0RuntimeState(
                node,
                runtime,
                preview,
                `Clip 0 connected • ${Math.trunc(preview.width)}x${Math.trunc(preview.height)} @ ${Number(preview.fps || 0).toFixed(3)} fps`,
            );
        } else {
            syncResolutionMirror(node, runtime);
            runtime.statusText = `Clip 0 connected • ${Math.trunc(preview.width)}x${Math.trunc(preview.height)} @ ${Number(preview.fps || 0).toFixed(3)} fps`;
            render(node, runtime);
            syncDomHeight(node, runtime, false);
            node.graph?.setDirtyCanvas(true, true);
        }
    } catch (error) {
        if (epoch === Number(runtime.continueVideoProbeEpoch || 0)) {
            runtime.continueVideoPreviewMeta = null;
            runtime.statusText = `Clip 0 metadata failed: ${String(error?.message || error)}`;
            render(node, runtime);
        }
    } finally {
        if (epoch === Number(runtime.continueVideoProbeEpoch || 0)) {
            runtime.continueVideoProbeBusy = false;
        }
    }
}

function invalidateAllGeneratedStateForContinueModeSwitch(runtime) {
    if (!runtime?.state) return;
    ensureModeClipState(runtime.state);
    for (const mode of ["ref2va", "fl2va"]) {
        for (const clip of runtime.state.mode_clips?.[mode] || []) {
            clip.validated = false;
        }
    }
    for (const clip of runtime.state.clips || []) clip.validated = false;
    runtime.modeValidationState = {};
    runtime.modeValidationOrder = {};
    runtime.cachedClipIds = new Set();
    runtime.validatedClipIds = new Set();
    runtime.computedIndices = new Set();
    runtime.computedClipIds = new Set();
    runtime.cachedCount = 0;
    runtime.validatedCount = 0;
    runtime.checkpointActive = false;
    runtime.checkpointInterrupted = false;
    runtime.checkpointSnapshotCount = 0;
    runtime.cacheStateRestored = false;
    runtime.state.load_token = `${Date.now().toString(36)}_${randomSeed().toString(36)}`;
}

async function invalidateContinueVideoModeCaches(node, runtime, generationMode, motionContext) {
    const response = await fetch(api.apiURL("/h3_extender/continue_video/invalidate_modes"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            owner_id: String(node?.id ?? ""),
            generation_mode: String(generationMode || "ref2va"),
            motion_context: motionContext !== false,
        }),
    });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok || !payload?.ok) {
        throw new Error(payload?.error || `Clip 0 mode invalidation failed (${response.status}).`);
    }
    return payload;
}

function refreshContinueVideoSocketState(node, runtime) {
    if (!node || !runtime) return;
    const entry = findInputEntry(node, "continue_existing_video");
    const connected = Boolean(entry && inputConnected(entry.input));
    const wasConnected = Boolean(runtime.continueVideoSocketConnected);
    runtime.continueVideoSocketConnected = connected;
    if (!connected) {
        runtime.continueVideoProbeEpoch = Number(runtime.continueVideoProbeEpoch || 0) + 1;
        if (runtime.suppressContinueVideoDisconnectClear) {
            runtime.suppressContinueVideoDisconnectClear = false;
            runtime.continueVideoSocketConnected = false;
            runtime.continueVideoProbeKey = "";
            return;
        }
        if (wasConnected || activeContinueVideoDescriptor(runtime)) {
            void clearContinueVideoAfterDisconnect(node, runtime);
        }
        return;
    }

    // Clip 0 bootstraps only the first generated clip. The user's active mode
    // remains authoritative for Clip 1 -> Clip 2+ (Motion ON, Motion OFF or
    // FL2VA), so connecting a VIDEO never changes generation mode by itself.
    void probeConnectedContinueVideo(node, runtime);
}

async function applyContinueVideoResizeSettings(node, runtime, nextResize) {
    if (!node || !runtime?.state) return;
    const source = activeContinueVideoDescriptor(runtime);
    if (!source) return;

    const before = continueVideoWorkingResolution(runtime, source);
    runtime.state.continue_video_resize = normalizedContinueVideoResize(nextResize);
    const resize = runtime.state.continue_video_resize;
    const after = continueVideoWorkingResolution(runtime, source);
    if (resize.mode === "auto") {
        const mpWidget = getWidget(node, "megapixels");
        if (mpWidget) mpWidget.value = resize.megapixels;
    } else if (resize.mode === "manual") {
        const widthWidget = getWidget(node, "width");
        const heightWidget = getWidget(node, "height");
        if (widthWidget) widthWidget.value = resize.width;
        if (heightWidget) heightWidget.value = resize.height;
    }

    updateHidden(node, runtime);
    captureNativeWorkflowState(node, runtime);
    syncResolutionMirror(node, runtime);

    const sameWorkingGeometry = Boolean(
        before?.compatible && after?.compatible
        && Number(before.width) === Number(after.width)
        && Number(before.height) === Number(after.height)
    );
    if (sameWorkingGeometry) {
        runtime.statusText = `Clip 0 working resolution • ${Math.trunc(after.width)}x${Math.trunc(after.height)}`;
        render(node, runtime);
        syncDomHeight(node, runtime, false);
        node.graph?.setDirtyCanvas(true, true);
        return;
    }

    runtime.statusText = "Clip 0 resize changed • invalidating generated chain…";
    render(node, runtime);

    try {
        await resetContinueVideoCache(node, runtime);
        resetClip0RuntimeState(node, runtime, source, "Clip 0 resize changed | generated chain invalidated");
    } catch (error) {
        console.warn("[MiniMax H3 Extender] Failed to reset Clip 0 cache after resize change", error);
        resetClip0RuntimeState(node, runtime, source, "Clip 0 resize changed | cache will be checked on Queue");
    }
}

function renderContinueVideoCard(node, runtime) {
    const source = activeContinueVideoDescriptor(runtime);
    if (!source || !runtime?.cards) return;

    const card = document.createElement("div");
    card.className = "h3-extender-card h3-extender-source-card";
    card.dataset.clipIndex = "source";
    card.style.flex = `0 0 ${CARD_WIDTH}px`;
    card.style.width = `${CARD_WIDTH}px`;
    card.style.boxSizing = "border-box";
    card.style.padding = "9px";
    card.style.borderRadius = "8px";
    card.style.background = "rgba(24,34,42,.82)";
    card.style.border = "2px solid rgba(90,175,235,.78)";
    card.style.display = "flex";
    card.style.flexDirection = "column";
    card.style.minHeight = `${cardMinHeightForState(runtime.state)}px`;

    const head = document.createElement("div");
    head.style.display = "flex";
    head.style.alignItems = "center";
    head.style.gap = "7px";
    head.style.marginBottom = "8px";
    const title = document.createElement("strong");
    title.textContent = "CLIP 0 — EXISTING VIDEO";
    title.style.flex = "1 1 auto";
    title.style.whiteSpace = "nowrap";
    const locked = document.createElement("span");
    locked.textContent = "LOCKED";
    locked.style.fontSize = "9px";
    locked.style.opacity = ".72";
    locked.style.border = "1px solid rgba(255,255,255,.22)";
    locked.style.borderRadius = "4px";
    locked.style.padding = "2px 4px";
    head.append(title, locked);
    card.appendChild(head);

    const name = document.createElement("div");
    name.textContent = source.original_name || "Existing video";
    name.title = source.original_name || "";
    name.style.fontSize = "12px";
    name.style.fontWeight = "600";
    name.style.whiteSpace = "nowrap";
    name.style.overflow = "hidden";
    name.style.textOverflow = "ellipsis";
    name.style.marginBottom = "8px";
    card.appendChild(name);

    const chooseRef = document.createElement("button");
    chooseRef.textContent = "Choose Ref";
    chooseRef.title = "Open Clip 0, choose a frame, and load it into a normal canonical Picture reference slot.";
    chooseRef.style.width = "100%";
    chooseRef.style.marginBottom = "8px";
    chooseRef.style.fontSize = "11px";
    chooseRef.disabled = Boolean(runtime.refBusy || runtime.projectOperationBusy || projectBusy(runtime));
    chooseRef.addEventListener("click", (event) => {
        event.preventDefault();
        if (!chooseRef.disabled) openClip0ReferencePicker(node, runtime);
    });
    card.appendChild(chooseRef);

    const frameCount = source.frame_count > 0
        ? source.frame_count
        : (source.duration > 0 && source.fps > 0 ? Math.round(source.duration * source.fps) : 0);
    const resize = normalizedContinueVideoResize(runtime.state?.continue_video_resize);
    const working = continueVideoWorkingResolution(runtime, source);
    const workingText = working?.compatible
        ? `${Math.trunc(working.width)} × ${Math.trunc(working.height)}`
        : "Incompatible — choose Auto / MP or Manual";
    const rows = [
        ["Source", `${Math.trunc(source.width)} × ${Math.trunc(source.height)}`],
        ["Working", workingText],
        ["FPS", source.fps > 0 ? `${source.fps.toFixed(3)} source → 24 working` : "24 working"],
        ["Duration", formatClip0Duration(source.duration)],
        ["Source frames", frameCount > 0 ? String(frameCount) : "—"],
        ["Audio", source.has_audio ? "Yes" : "No"],
    ];
    if (source.video_codec) rows.push(["Video codec", source.video_codec]);
    if (source.audio_codec) rows.push(["Audio codec", source.audio_codec]);
    for (const [label, value] of rows) {
        const row = document.createElement("div");
        row.style.display = "flex";
        row.style.justifyContent = "space-between";
        row.style.gap = "8px";
        row.style.fontSize = "11px";
        row.style.marginBottom = "5px";
        const l = document.createElement("span");
        l.textContent = label;
        l.style.opacity = ".65";
        const v = document.createElement("span");
        v.textContent = value;
        v.style.textAlign = "right";
        v.style.overflow = "hidden";
        v.style.textOverflow = "ellipsis";
        row.append(l, v);
        card.appendChild(row);
    }

    const resizeBox = document.createElement("div");
    resizeBox.style.marginTop = "7px";
    resizeBox.style.paddingTop = "7px";
    resizeBox.style.borderTop = "1px solid rgba(255,255,255,.12)";

    const resizeHead = document.createElement("div");
    resizeHead.textContent = "Working resize";
    resizeHead.style.fontSize = "10px";
    resizeHead.style.fontWeight = "700";
    resizeHead.style.opacity = ".78";
    resizeHead.style.marginBottom = "5px";
    resizeBox.appendChild(resizeHead);

    const modeSelect = document.createElement("select");
    modeSelect.style.width = "100%";
    modeSelect.style.fontSize = "11px";
    modeSelect.style.marginBottom = "5px";
    modeSelect.title = "Resize only the disk working copy. The original source file remains unchanged.";
    for (const [value, label] of [["original", "Original"], ["auto", "Auto / MP"], ["manual", "Manual"]]) {
        const option = document.createElement("option");
        option.value = value;
        option.textContent = label;
        option.selected = resize.mode === value;
        modeSelect.appendChild(option);
    }
    modeSelect.addEventListener("change", () => {
        void applyContinueVideoResizeSettings(node, runtime, { ...resize, mode: modeSelect.value });
    });
    resizeBox.appendChild(modeSelect);

    if (resize.mode === "auto") {
        const row = document.createElement("div");
        row.style.display = "flex";
        row.style.alignItems = "center";
        row.style.gap = "6px";
        const label = document.createElement("span");
        label.textContent = "MP";
        label.style.fontSize = "10px";
        label.style.opacity = ".65";
        const input = document.createElement("input");
        input.type = "number";
        input.min = "0.01";
        input.max = "16";
        input.step = "0.01";
        input.value = Number(resize.megapixels).toFixed(2);
        input.style.width = "78px";
        input.style.marginLeft = "auto";
        input.addEventListener("change", () => {
            const value = Math.max(0.01, Math.min(16, Number(input.value) || DEFAULT_MEGAPIXELS));
            void applyContinueVideoResizeSettings(node, runtime, { ...resize, megapixels: value });
        });
        row.append(label, input);
        resizeBox.appendChild(row);
    } else if (resize.mode === "manual") {
        const row = document.createElement("div");
        row.style.display = "flex";
        row.style.alignItems = "center";
        row.style.gap = "5px";
        const widthInput = document.createElement("input");
        const heightInput = document.createElement("input");
        for (const input of [widthInput, heightInput]) {
            input.type = "number";
            input.min = "32";
            input.max = String(MAX_RESOLUTION);
            input.step = "32";
            input.style.width = "72px";
            input.style.minWidth = "0";
        }
        widthInput.value = String(Math.trunc(resize.width));
        heightInput.value = String(Math.trunc(resize.height));
        const x = document.createElement("span");
        x.textContent = "×";
        x.style.opacity = ".55";
        const commitManual = () => {
            void applyContinueVideoResizeSettings(node, runtime, {
                ...resize,
                width: Math.max(32, Math.min(MAX_RESOLUTION, Number(widthInput.value) || resize.width)),
                height: Math.max(32, Math.min(MAX_RESOLUTION, Number(heightInput.value) || resize.height)),
            });
        };
        widthInput.addEventListener("change", commitManual);
        heightInput.addEventListener("change", commitManual);
        row.append(widthInput, x, heightInput);
        resizeBox.appendChild(row);
    } else if (working && !working.compatible) {
        const warning = document.createElement("div");
        warning.textContent = "Original size is not H3-compatible. Select Auto / MP or Manual.";
        warning.style.fontSize = "10px";
        warning.style.lineHeight = "1.3";
        warning.style.opacity = ".78";
        warning.style.marginTop = "3px";
        resizeBox.appendChild(warning);
    }

    const resizeNote = document.createElement("div");
    resizeNote.textContent = "Resize + 24 fps are applied together once to the disk working copy.";
    resizeNote.style.fontSize = "9px";
    resizeNote.style.opacity = ".55";
    resizeNote.style.marginTop = "5px";
    resizeNote.style.lineHeight = "1.25";
    resizeBox.appendChild(resizeNote);
    card.appendChild(resizeBox);

    const explanation = document.createElement("div");
    explanation.textContent = "Full Clip 0 is prepended to Preview/Final. Only its tail is VAE-encoded to bootstrap Clip 1 Motion Context.";
    explanation.style.fontSize = "10px";
    explanation.style.opacity = ".62";
    explanation.style.marginTop = "7px";
    explanation.style.lineHeight = "1.35";
    card.appendChild(explanation);

    runtime.cards.appendChild(card);
}

async function uploadLocalMedia(node, runtime, clipIndex, kind, file) {
    const clip = runtime?.state?.clips?.[clipIndex];
    if (!clip || !file || !["video", "audio"].includes(kind)) return false;
    const slot = firstFreeLocalSlot(node, runtime, clip, kind);
    const label = kind === "video" ? "Video" : "Audio";
    const limit = kind === "video" ? MAX_VIDEO_REFS : MAX_STANDALONE_AUDIO_REFS;
    if (slot === null) {
        alert(`No free ${label} slot remains for this clip (global + local maximum is ${limit}).`);
        return false;
    }
    runtime.refBusy = true;
    runtime.statusText = `Loading local ${label} ${slot} for Clip ${clipIndex + 1}…`;
    render(node, runtime);
    try {
        const form = new FormData();
        form.append("kind", kind);
        form.append("media_file", file, file.name);
        const response = await fetch(api.apiURL("/h3_extender/local_media/upload"), { method: "POST", body: form });
        const payload = await response.json().catch(() => ({}));
        if (!response.ok || !payload?.ok || !payload?.media) {
            throw new Error(payload?.error || `Local ${kind} upload failed (${response.status}).`);
        }
        const media = normalizeMediaDescriptor(payload.media, kind);
        if (!media) throw new Error(`Backend returned invalid local ${kind} metadata.`);
        if (!(await prepareLocalRefMutation(node, runtime, clipIndex))) return false;
        clip.local_refs = normalizeLocalRefs(clip.local_refs);
        const key = kind === "video" ? "videos" : "audios";
        clip.local_refs[key].push({ slot, media });
        clip.local_refs = normalizeLocalRefs(clip.local_refs);
        updateHidden(node, runtime);
        captureNativeWorkflowState(node, runtime);
        syncDynamicAVReferenceInputs(node, runtime);
        runtime.statusText = `Clip ${clipIndex + 1}: local ${label} ${slot} loaded`;
        return true;
    } catch (error) {
        runtime.statusText = `Local ${kind} load failed`;
        alert(String(error?.message || error));
        return false;
    } finally {
        runtime.refBusy = false;
        render(node, runtime);
    }
}

async function removeLocalRef(node, runtime, clipIndex, kind, slot) {
    const clip = runtime?.state?.clips?.[clipIndex];
    if (!clip) return false;
    if (!(await prepareLocalRefMutation(node, runtime, clipIndex))) return false;
    const local = normalizeLocalRefs(clip.local_refs);
    const key = kind === "picture" ? "images" : (kind === "video" ? "videos" : "audios");
    local[key] = local[key].filter((item) => Number(item.slot) !== Number(slot));
    clip.local_refs = normalizeLocalRefs(local);
    updateHidden(node, runtime);
    captureNativeWorkflowState(node, runtime);
    syncDynamicAVReferenceInputs(node, runtime);
    runtime.statusText = `Clip ${clipIndex + 1}: local ${kind} ${slot} removed`;
    render(node, runtime);
    return true;
}

function openLocalRefsPanel(node, runtime, clipIndex) {
    const clip = runtime?.state?.clips?.[clipIndex];
    if (!clip || String(runtime.state?.generation_mode || "ref2va") !== "ref2va") return;
    if (projectBusy(runtime) || runtime.refBusy || runtime.projectOperationBusy) return;
    clip.local_refs = normalizeLocalRefs(clip.local_refs);

    // Only one local-refs manager should be open at a time.
    try {
        runtime.localRefsPanel?.overlay?.remove();
    } catch (_) {}

    const overlay = document.createElement("div");
    overlay.style.position = "fixed";
    overlay.style.inset = "0";
    overlay.style.zIndex = "100000";
    overlay.style.background = "rgba(0,0,0,.70)";
    overlay.style.display = "flex";
    overlay.style.alignItems = "center";
    overlay.style.justifyContent = "center";
    overlay.style.padding = "20px";
    overlay.style.boxSizing = "border-box";

    const panel = document.createElement("div");
    panel.style.width = "min(620px, 94vw)";
    panel.style.maxHeight = "86vh";
    panel.style.overflow = "auto";
    panel.style.background = "#1a1a1a";
    panel.style.border = "1px solid rgba(255,255,255,.18)";
    panel.style.borderRadius = "10px";
    panel.style.boxShadow = "0 18px 60px rgba(0,0,0,.65)";
    panel.style.padding = "14px";
    panel.style.boxSizing = "border-box";
    overlay.appendChild(panel);

    const close = () => {
        if (runtime.localRefsPanel?.overlay === overlay) runtime.localRefsPanel = null;
        overlay.remove();
    };
    // Treat this as an explicit dialog: clicking the dimmed background must
    // not close it while the user is managing several references. Finish with
    // the Validate button (or use the small × as a quick close).
    overlay.addEventListener("click", (event) => {
        if (event.target === overlay) {
            event.preventDefault();
            event.stopPropagation();
        }
    });
    panel.addEventListener("click", (event) => event.stopPropagation());

    const renderContents = () => {
        const liveClip = runtime?.state?.clips?.[clipIndex];
        if (!liveClip) {
            close();
            return;
        }
        liveClip.local_refs = normalizeLocalRefs(liveClip.local_refs);
        panel.replaceChildren();

        const header = document.createElement("div");
        header.style.display = "flex";
        header.style.alignItems = "center";
        header.style.justifyContent = "space-between";
        header.style.gap = "10px";
        const title = document.createElement("strong");
        title.textContent = `Local References — Clip ${clipIndex + 1}`;
        const closeBtn = document.createElement("button");
        closeBtn.textContent = "×";
        closeBtn.style.width = "28px";
        closeBtn.style.height = "26px";
        closeBtn.style.padding = "0";
        closeBtn.addEventListener("click", close);
        header.append(title, closeBtn);
        panel.appendChild(header);

        const occupied = globalReferenceOccupancy(node, runtime);
        const conflicts = localRefsConflictSummary(node, runtime, liveClip);
        const summary = document.createElement("div");
        summary.style.fontSize = "11px";
        summary.style.lineHeight = "1.45";
        summary.style.opacity = ".78";
        summary.style.margin = "8px 0 12px";
        summary.textContent =
            `${occupied.pictures.size} global Picture(s) • ${occupied.videos.size} global Video(s) • ${occupied.audios.size} global Audio slot(s). ` +
            `Local refs take the first free logical slot; that same global slot is locked while any clip uses it locally. Global refs remain active on every clip. Mixed H3 limit: ${MAX_MIXED_REFS}.`;
        panel.appendChild(summary);

        if (conflicts.length) {
            const warning = document.createElement("div");
            warning.textContent = `⚠ Global/local slot conflict: ${conflicts.join(", ")}. Local references have priority; the conflicting global slot is ignored for this clip.`;
            warning.style.padding = "7px 9px";
            warning.style.marginBottom = "10px";
            warning.style.borderRadius = "6px";
            warning.style.background = "rgba(180,70,40,.28)";
            warning.style.fontSize = "11px";
            panel.appendChild(warning);
        }

        const makePicker = (accept, handler) => {
            const input = document.createElement("input");
            input.type = "file";
            input.accept = accept;
            input.style.display = "none";
            input.addEventListener("change", async () => {
                const file = input.files?.[0];
                if (!file) return;
                // Keep the manager open while the upload/mutation happens.
                // Reset the picker so selecting the same file again still fires.
                input.value = "";
                const changed = await handler(file);
                if (changed && overlay.isConnected) renderContents();
            });
            panel.appendChild(input);
            return input;
        };
        const picInput = makePicker("image/*", (file) => uploadLocalPicture(node, runtime, clipIndex, file));
        const vidInput = makePicker("video/*,.mp4,.mov,.mkv,.webm,.avi", (file) => uploadLocalMedia(node, runtime, clipIndex, "video", file));
        const audInput = makePicker("audio/*,.wav,.mp3,.flac,.m4a,.aac,.ogg", (file) => uploadLocalMedia(node, runtime, clipIndex, "audio", file));

        const buttonRow = document.createElement("div");
        buttonRow.style.display = "grid";
        buttonRow.style.gridTemplateColumns = "1fr 1fr 1fr";
        buttonRow.style.gap = "7px";
        buttonRow.style.marginBottom = "12px";
        const addButton = (label, kind, input) => {
            const b = document.createElement("button");
            b.textContent = label;
            b.disabled = firstFreeLocalSlot(node, runtime, liveClip, kind) === null;
            b.title = b.disabled ? `No free ${kind} slot remains` : `Add one clip-local ${kind} reference`;
            b.addEventListener("click", () => input.click());
            return b;
        };
        buttonRow.append(
            addButton("+ Picture", "picture", picInput),
            addButton("+ Video", "video", vidInput),
            addButton("+ Audio", "audio", audInput),
        );
        panel.appendChild(buttonRow);

        const local = normalizeLocalRefs(liveClip.local_refs);
        const rows = [
            ...local.images.map((item) => ({ kind: "picture", slot: item.slot, payload: item.ref })),
            ...local.videos.map((item) => ({ kind: "video", slot: item.slot, payload: item.media })),
            ...local.audios.map((item) => ({ kind: "audio", slot: item.slot, payload: item.media })),
        ].sort((a, b) => a.kind.localeCompare(b.kind) || a.slot - b.slot);

        if (!rows.length) {
            const empty = document.createElement("div");
            empty.textContent = "No local references on this clip.";
            empty.style.padding = "16px 4px";
            empty.style.opacity = ".55";
            empty.style.fontSize = "11px";
            panel.appendChild(empty);
        }

        for (const row of rows) {
            const line = document.createElement("div");
            line.style.display = "grid";
            line.style.gridTemplateColumns = row.kind === "picture"
                ? "52px minmax(0,1fr) 28px"
                : "minmax(0,1fr) 28px";
            line.style.gap = "7px";
            line.style.alignItems = "center";
            line.style.padding = "7px 0";
            line.style.borderTop = "1px solid rgba(255,255,255,.08)";

            if (row.kind === "picture") {
                const thumb = document.createElement("img");
                thumb.src = refImageUrl(row.payload);
                thumb.alt = `Clip ${clipIndex + 1} Picture ${row.slot}`;
                thumb.title = `Picture ${row.slot} — double-click to edit`;
                thumb.style.width = "48px";
                thumb.style.height = "38px";
                thumb.style.objectFit = "contain";
                thumb.style.background = "rgba(0,0,0,.25)";
                thumb.style.borderRadius = "4px";
                thumb.style.cursor = "pointer";
                thumb.draggable = false;
                thumb.addEventListener("dblclick", (event) => {
                    event.preventDefault();
                    event.stopPropagation();
                    close();
                    openReferenceEditor(node, runtime, -1, row.payload, {
                        kind: "local_picture",
                        clipIndex,
                        slot: row.slot,
                    });
                });
                line.appendChild(thumb);

                const label = document.createElement("strong");
                label.style.fontSize = "11px";
                label.textContent = `Picture ${row.slot}`;
                line.appendChild(label);
            } else {
                const mediaCell = document.createElement("div");
                mediaCell.style.minWidth = "0";
                mediaCell.style.display = "flex";
                mediaCell.style.flexDirection = "column";
                mediaCell.style.gap = "5px";

                const mediaHeader = document.createElement("div");
                mediaHeader.style.display = "flex";
                mediaHeader.style.alignItems = "baseline";
                mediaHeader.style.justifyContent = "space-between";
                mediaHeader.style.gap = "8px";

                const label = document.createElement("strong");
                label.style.fontSize = "11px";
                label.textContent = `${row.kind === "video" ? "Video" : "Audio"} ${row.slot}`;
                mediaHeader.appendChild(label);

                const dur = Number(row.payload?.duration || 0);
                if (dur > 0) {
                    const meta = document.createElement("span");
                    meta.textContent = `${dur.toFixed(1)} s`;
                    meta.style.fontSize = "10px";
                    meta.style.opacity = ".65";
                    mediaHeader.appendChild(meta);
                }
                mediaCell.appendChild(mediaHeader);

                const src = localMediaPreviewUrl(row.payload);
                if (row.kind === "video") {
                    const player = document.createElement("video");
                    player.src = src;
                    player.controls = true;
                    player.preload = "metadata";
                    player.playsInline = true;
                    player.style.display = "block";
                    player.style.width = "100%";
                    player.style.maxHeight = "150px";
                    player.style.objectFit = "contain";
                    player.style.background = "#080808";
                    player.style.borderRadius = "6px";
                    player.title = `Video ${row.slot}`;
                    mediaCell.appendChild(player);
                } else {
                    const player = document.createElement("audio");
                    player.src = src;
                    player.controls = true;
                    player.preload = "metadata";
                    player.style.display = "block";
                    player.style.width = "100%";
                    player.style.height = "32px";
                    player.title = `Audio ${row.slot}`;
                    mediaCell.appendChild(player);
                }
                line.appendChild(mediaCell);
            }

            const remove = document.createElement("button");
            remove.textContent = "×";
            remove.title = "Remove local reference";
            remove.style.width = "28px";
            remove.style.height = "24px";
            remove.style.padding = "0";
            remove.addEventListener("click", async () => {
                remove.disabled = true;
                const changed = await removeLocalRef(node, runtime, clipIndex, row.kind, row.slot);
                if (changed && overlay.isConnected) renderContents();
                else remove.disabled = false;
            });
            line.appendChild(remove);
            panel.appendChild(line);
        }

        const footer = document.createElement("div");
        footer.style.display = "flex";
        footer.style.justifyContent = "flex-end";
        footer.style.gap = "8px";
        footer.style.marginTop = "14px";
        footer.style.paddingTop = "12px";
        footer.style.borderTop = "1px solid rgba(255,255,255,.10)";

        const validateBtn = document.createElement("button");
        validateBtn.type = "button";
        validateBtn.textContent = "Validate";
        validateBtn.style.minWidth = "96px";
        validateBtn.style.height = "30px";
        validateBtn.style.fontWeight = "600";
        validateBtn.addEventListener("click", close);
        footer.appendChild(validateBtn);
        panel.appendChild(footer);
    };

    document.body.appendChild(overlay);
    runtime.localRefsPanel = { overlay, clipIndex, refresh: renderContents, close };
    renderContents();
}

async function uploadClipFrame(node, runtime, clipIndex, kind, file, guideIndex = -1) {
    if (!node || !runtime || !file) return;
    const clip = runtime.state?.clips?.[clipIndex];
    if (!clip || !["first", "last", "guide"].includes(kind)) return;
    if (projectBusy(runtime)) {
        alert("Wait for the current clip generation to finish before changing an FL2VA keyframe.");
        return;
    }
    if (kind === "guide" && (!Number.isInteger(guideIndex) || guideIndex < 0 || guideIndex > MAX_FL2VA_GUIDES)) return;
    runtime.refBusy = true;
    const label = kind === "guide" ? `guide ${guideIndex + 1}` : `${kind} frame`;
    runtime.statusText = `Loading Clip ${clipIndex + 1} ${label}: ${file.name}…`;
    render(node, runtime);
    try {
        const form = new FormData();
        form.append("ref_file", file, file.name);
        const response = await fetch(api.apiURL("/h3_extender/ref/upload"), { method: "POST", body: form });
        const payload = await response.json().catch(() => ({}));
        if (!response.ok || !payload?.ok || !payload?.ref) {
            throw new Error(payload?.error || `FL2VA frame upload failed (${response.status}).`);
        }
        const ref = normalizeRefDescriptor(payload.ref);
        if (!ref) throw new Error("The backend returned invalid FL2VA frame metadata.");

        if (kind === "guide") {
            clip.guides = normalizeGuideList(clip);
            if (guideIndex < clip.guides.length) {
                clip.guides[guideIndex].frame = ref;
            } else if (guideIndex === clip.guides.length && clip.guides.length < MAX_FL2VA_GUIDES) {
                clip.guides.push({ frame: ref, frame_idx: 0 });
            } else {
                throw new Error(`A maximum of ${MAX_FL2VA_GUIDES} image guides is supported per FL2VA clip.`);
            }
        } else {
            clip[`${kind}_frame`] = ref;
            if (kind === "first" && String(clip.first_source || "manual") === "previous_clip") {
                clip.first_source = "manual";
                invalidateFl2vaPlanAndFollowers(runtime, clipIndex, true);
            }
        }
        updateHidden(node, runtime);
        captureNativeWorkflowState(node, runtime);
        runtime.statusText = kind === "guide"
            ? `Clip ${clipIndex + 1} Guide ${guideIndex + 1} loaded`
            : `Clip ${clipIndex + 1} ${kind} frame loaded`;
    } catch (error) {
        runtime.statusText = "FL2VA frame load failed";
        alert(String(error?.message || error));
    } finally {
        runtime.refBusy = false;
        render(node, runtime);
    }
}

function removeClipFrame(node, runtime, clipIndex, kind, guideIndex = -1) {
    const clip = runtime?.state?.clips?.[clipIndex];
    if (!clip || !["first", "last", "guide"].includes(kind)) return;
    if (kind === "guide") {
        clip.guides = normalizeGuideList(clip);
        if (!Number.isInteger(guideIndex) || guideIndex < 0 || guideIndex >= clip.guides.length) return;
        clip.guides.splice(guideIndex, 1);
    } else {
        clip[`${kind}_frame`] = null;
    }
    updateHidden(node, runtime);
    captureNativeWorkflowState(node, runtime);
    render(node, runtime);
}

function removeReference(node, runtime, slotIndex) {
    if (!runtime?.refsState?.refs?.[slotIndex]) return;
    if (projectBusy(runtime)) {
        alert("Wait for the current clip generation to finish before changing a reference image.");
        return;
    }
    const oldName = runtime.refsState.refs[slotIndex]?.original_name || `Ref ${slotIndex + 1}`;
    runtime.refsState.refs[slotIndex] = null;

    // Nodes 2.0 can postpone the custom DOM-widget repaint triggered through
    // graph.change()/setDirtyCanvas until the next node interaction. Redraw the
    // reference strip from the already-updated runtime state immediately so the
    // slot becomes visibly free on the first click. A second redraw on the next
    // animation frame wins over any deferred Vue/LiteGraph paint from this same
    // pointer event without changing reference/invalidation semantics.
    renderReferences(node, runtime);
    node.graph?.setDirtyCanvas?.(true, true);

    handleReferenceChange(node, runtime, `${oldName} removed`);

    requestAnimationFrame(() => {
        if (!runtime?.refsRow) return;
        if (runtime.state?.generation_mode === "fl2va") return;
        renderReferences(node, runtime);
        node.graph?.setDirtyCanvas?.(true, true);
    });
}

function nodeIs(node, className) {
    return node?.comfyClass === className || node?.type === className;
}

function connectedFinalDecode(node) {
    const graph = node?.graph || app.graph;
    if (!graph) return null;
    const output = (node.outputs || []).find((o) => o?.name === "cache") || node.outputs?.[0];
    for (const linkId of output?.links || []) {
        const link = graph.links?.[linkId];
        if (!link) continue;
        const target = graph.getNodeById?.(link.target_id)
            || (graph._nodes || []).find((n) => String(n?.id) === String(link.target_id));
        if (target && nodeIs(target, FINAL_TARGET)) return target;
    }
    return null;
}

function colorMediaUrl(info) {
    const params = new URLSearchParams();
    params.set("filename", info?.filename || "");
    params.set("type", info?.type || "temp");
    params.set("subfolder", info?.subfolder || "");
    return api.apiURL("/view?" + params.toString());
}

function colorAtTimelineTime(timeline, time, targetIndex, liveAdjustment) {
    const t = Number(time || 0);
    for (const item of timeline || []) {
        const start = Number(item?.start || 0);
        const end = Number(item?.end || start);
        if (t >= start && t < end) {
            if (Number(item?.index) === Number(targetIndex)) return liveAdjustment;
            return normalizeColorAdjustment(item?.adjustment);
        }
    }
    return normalizeColorAdjustment();
}

function closeColorEditor(overlay) {
    try {
        const video = overlay?.querySelector?.("video");
        if (video) {
            video.pause();
            video.removeAttribute("src");
            video.load();
        }
    } catch (_) {}
    overlay?.remove?.();
}

async function openClipColorEditor(node, runtime, clipIndex) {
    const finalNode = connectedFinalDecode(node);
    if (!finalNode) {
        alert("Connect the Extender cache output to Final Decode / Preview first.");
        return;
    }

    const params = new URLSearchParams();
    params.set("owner_id", String(node.id));
    params.set("final_id", String(finalNode.id));
    params.set("clip_index", String(clipIndex));
    params.set("clip_id", String(runtime.state?.clips?.[clipIndex]?.id || ""));
    params.set("mode", String(runtime.state?.generation_mode || "ref2va"));
    params.set("motion_context", runtime.state?.motion_context === false ? "false" : "true");

    let payload;
    try {
        const response = await fetch(
            api.apiURL("/h3_extender/color_editor_info?" + params.toString())
        );
        payload = await response.json().catch(() => ({}));
        if (!response.ok || !payload?.ok) {
            throw new Error(payload?.error || `Color editor failed (${response.status}).`);
        }
    } catch (error) {
        alert(`Color editor unavailable:\n${error?.message || error}`);
        return;
    }

    const timeline = Array.isArray(payload.timeline) ? payload.timeline : [];
    const target = timeline.find((item) => Number(item?.index) === Number(clipIndex));
    if (!target || !payload?.video?.filename) {
        alert("The decoded clip preview is not available yet.");
        return;
    }

    const clip = runtime.state.clips[clipIndex];
    let adjustment = normalizeColorAdjustment(
        clip?.color_adjustment || target?.adjustment
    );

    const overlay = document.createElement("div");
    overlay.style.position = "fixed";
    overlay.style.inset = "0";
    overlay.style.zIndex = "100000";
    overlay.style.background = "rgba(0,0,0,.78)";
    overlay.style.display = "flex";
    overlay.style.alignItems = "center";
    overlay.style.justifyContent = "center";
    overlay.style.padding = "24px";
    overlay.style.boxSizing = "border-box";

    const dialog = document.createElement("div");
    dialog.style.width = "min(1040px, 94vw)";
    dialog.style.maxHeight = "92vh";
    dialog.style.overflow = "auto";
    dialog.style.background = "#171717";
    dialog.style.color = "#f0f0f0";
    dialog.style.border = "1px solid rgba(255,255,255,.18)";
    dialog.style.borderRadius = "10px";
    dialog.style.boxShadow = "0 18px 60px rgba(0,0,0,.65)";
    dialog.style.padding = "14px";
    dialog.style.boxSizing = "border-box";

    const header = document.createElement("div");
    header.style.display = "flex";
    header.style.alignItems = "center";
    header.style.justifyContent = "space-between";
    header.style.gap = "12px";
    header.style.marginBottom = "10px";

    const title = document.createElement("strong");
    const clipName = String(clip?.name || "").trim();
    title.textContent = `Color Edit — Clip ${clipIndex + 1}${clipName ? ` — ${clipName}` : ""}`;
    title.style.fontSize = "15px";

    const close = document.createElement("button");
    close.textContent = "✕";
    close.title = "Close";
    close.style.width = "30px";
    close.style.height = "26px";
    close.style.cursor = "pointer";
    close.addEventListener("click", () => closeColorEditor(overlay));
    header.append(title, close);

    const video = document.createElement("video");
    video.controls = true;
    video.playsInline = true;
    video.preload = "auto";
    video.style.display = "block";
    video.style.width = "100%";
    video.style.maxHeight = "58vh";
    video.style.objectFit = "contain";
    video.style.background = "#000";
    video.style.borderRadius = "6px";

    const totalEnd = timeline.length ? Number(timeline[timeline.length - 1]?.end || 0) : Number(target.end || 0);
    const loopStart = Math.max(0, Number(target.start || 0) - 2.0);
    const loopEnd = Math.min(totalEnd, Number(target.end || 0) + 2.0);

    const loopInfo = document.createElement("div");
    loopInfo.textContent = `Loop: ${loopStart.toFixed(2)}s → ${loopEnd.toFixed(2)}s  •  target ${Number(target.start).toFixed(2)}s → ${Number(target.end).toFixed(2)}s`;
    loopInfo.style.fontSize = "11px";
    loopInfo.style.opacity = ".72";
    loopInfo.style.margin = "7px 0 10px";

    const controls = document.createElement("div");
    controls.style.display = "grid";
    controls.style.gridTemplateColumns = "1fr";
    controls.style.gap = "8px";

    const valueInputs = {};
    const sliderRows = [];
    const makeSlider = (key, label, min, max) => {
        const row = document.createElement("div");
        row.style.display = "grid";
        row.style.gridTemplateColumns = "100px 1fr 64px";
        row.style.gap = "10px";
        row.style.alignItems = "center";

        const text = document.createElement("span");
        text.textContent = label;
        text.style.fontSize = "12px";

        const slider = document.createElement("input");
        slider.type = "range";
        slider.min = String(min);
        slider.max = String(max);
        slider.step = "1";
        slider.value = String(Math.round(adjustment[key]));
        slider.style.width = "100%";

        const number = document.createElement("input");
        number.type = "number";
        number.min = String(min);
        number.max = String(max);
        number.step = "1";
        number.value = String(Math.round(adjustment[key]));
        number.style.width = "64px";
        number.style.boxSizing = "border-box";
        number.style.background = "rgba(0,0,0,.35)";
        number.style.color = "inherit";
        number.style.border = "1px solid rgba(255,255,255,.18)";
        number.style.borderRadius = "4px";
        number.style.padding = "3px 5px";

        const update = (raw) => {
            const n = Math.max(min, Math.min(max, Number(raw)));
            adjustment = { ...adjustment, [key]: Number.isFinite(n) ? n : 100 };
            slider.value = String(Math.round(adjustment[key]));
            number.value = String(Math.round(adjustment[key]));
            updateLiveFilter();
        };
        slider.addEventListener("input", () => update(slider.value));
        number.addEventListener("input", () => update(number.value));
        valueInputs[key] = { slider, number, update };
        row.append(text, slider, number);
        sliderRows.push(row);
        controls.appendChild(row);
    };

    const updateLiveFilter = () => {
        const c = colorAtTimelineTime(timeline, video.currentTime, clipIndex, adjustment);
        video.style.filter = cssColorFilter(c);
    };

    makeSlider("saturation", "Saturation", 0, 200);
    makeSlider("contrast", "Contrast", 50, 150);
    makeSlider("brightness", "Brightness", 50, 150);

    const buttons = document.createElement("div");
    buttons.style.display = "flex";
    buttons.style.justifyContent = "flex-end";
    buttons.style.gap = "8px";
    buttons.style.marginTop = "12px";

    const reset = document.createElement("button");
    reset.textContent = "Reset";
    reset.title = "Return this clip to neutral 100 / 100 / 100";
    reset.addEventListener("click", () => {
        adjustment = normalizeColorAdjustment();
        for (const [key, pair] of Object.entries(valueInputs)) {
            pair.slider.value = String(Math.round(adjustment[key]));
            pair.number.value = String(Math.round(adjustment[key]));
        }
        updateLiveFilter();
    });

    const cancel = document.createElement("button");
    cancel.textContent = "Cancel";
    cancel.addEventListener("click", () => closeColorEditor(overlay));

    const apply = document.createElement("button");
    apply.textContent = "Apply";
    apply.style.fontWeight = "700";
    apply.style.minWidth = "84px";
    apply.addEventListener("click", async () => {
        apply.disabled = true;
        apply.textContent = "Applying...";
        try {
            const response = await fetch(api.apiURL("/h3_extender/color_adjust"), {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    owner_id: String(node.id),
                    clip_index: Number(clipIndex),
                    clip_id: String(clip?.id || ""),
                    generation_mode: String(runtime.state?.generation_mode || "ref2va"),
                    motion_context: runtime.state?.motion_context !== false,
                    adjustment: normalizeColorAdjustment(adjustment),
                }),
            });
            const result = await response.json().catch(() => ({}));
            if (!response.ok || !result?.ok) {
                throw new Error(result?.error || `Color adjustment failed (${response.status}).`);
            }
            clip.color_adjustment = normalizeColorAdjustment(result.adjustment);
            updateHidden(node, runtime);
            runtime.statusText = result.modified
                ? `Clip ${clipIndex + 1} color correction saved`
                : `Clip ${clipIndex + 1} color correction reset`;
            render(node, runtime);
            window.dispatchEvent(new CustomEvent("h3-extender-color-updated", {
                detail: {
                    owner_id: String(node.id),
                    color_timeline: Array.isArray(result.timeline) ? result.timeline : [],
                },
            }));
            node.graph?.setDirtyCanvas(true, true);
            closeColorEditor(overlay);
        } catch (error) {
            alert(`Color adjustment failed:\n${error?.message || error}`);
            apply.disabled = false;
            apply.textContent = "Apply";
        }
    });

    buttons.append(reset, cancel, apply);
    dialog.append(header, video, loopInfo, controls, buttons);
    overlay.appendChild(dialog);
    document.body.appendChild(overlay);

    overlay.addEventListener("mousedown", (event) => {
        if (event.target === overlay) closeColorEditor(overlay);
    });
    const keyHandler = (event) => {
        if (event.key === "Escape" && overlay.isConnected) {
            closeColorEditor(overlay);
            document.removeEventListener("keydown", keyHandler);
        }
    };
    document.addEventListener("keydown", keyHandler);

    video.addEventListener("loadedmetadata", () => {
        video.currentTime = loopStart;
        updateLiveFilter();
        video.play().catch(() => {});
    });
    video.addEventListener("timeupdate", () => {
        if (video.currentTime >= loopEnd - 0.015 || video.currentTime < loopStart - 0.05) {
            video.currentTime = loopStart;
        }
        updateLiveFilter();
    });
    video.addEventListener("seeked", updateLiveFilter);
    if (typeof video.requestVideoFrameCallback === "function") {
        const colorFrameTick = () => {
            if (!overlay.isConnected) return;
            if (video.currentTime >= loopEnd - 0.015 || video.currentTime < loopStart - 0.05) {
                video.currentTime = loopStart;
            }
            updateLiveFilter();
            video.requestVideoFrameCallback(colorFrameTick);
        };
        video.requestVideoFrameCallback(colorFrameTick);
    }
    video.src = colorMediaUrl(payload.video) + "&t=" + Date.now();
    video.load();
}

function collectWidgetValues(node, names) {
    const out = {};
    for (const name of names) {
        const widget = getWidget(node, name);
        if (widget) out[name] = widget.value;
    }
    return out;
}

function collectConnectionSummary(node) {
    const out = {};
    for (const input of node?.inputs || []) {
        out[String(input?.name || "")] = input?.link != null;
    }
    return out;
}

function collectProjectPayload(node, runtime) {
    updateHidden(node, runtime);
    updateRefsHidden(node, runtime);
    const finalNode = connectedFinalDecode(node);
    const settings = collectWidgetValues(node, PROJECT_WIDGETS);
    // A portable .ext archive represents the currently selected generation
    // mode only. Workflow serialization keeps both independent card timelines,
    // but the project archive must not retain dangling inactive FL2VA frame ids.
    settings.clips_json = serializeProjectState(runtime.state);
    // In Auto mode the visible width/height widgets are mirrors of the active
    // derived resolution. Preserve the user's Manual fallback separately so a
    // later Auto -> Manual switch restores what they actually entered.
    settings.width = Number(runtime.manualWidth || settings.width || 896);
    settings.height = Number(runtime.manualHeight || settings.height || 576);
    return {
        schema_version: 2,
        extender: {
            class_name: TARGET,
            generation_mode: String(runtime.state?.generation_mode || getWidget(node, "generation_mode")?.value || "ref2va"),
            motion_context: runtime.state?.motion_context !== false,
            node_title: String(node?.title || "MiniMax H3 Extender"),
            settings,
            resolution: {
                mode: String(getWidget(node, "resolution_mode")?.value || "manual"),
                megapixels: Number(getWidget(node, "megapixels")?.value ?? 0.40),
                manual_width: Number(runtime.manualWidth || settings.width || 0),
                manual_height: Number(runtime.manualHeight || settings.height || 0),
                resolved_width: Number(runtime.resolvedWidth || runtime.expectedResolution?.width || 0),
                resolved_height: Number(runtime.resolvedHeight || runtime.expectedResolution?.height || 0),
                guide_ref: String(runtime.resolutionGuide || ""),
                fallback: Boolean(runtime.resolutionFallback),
            },
            clips_json: serializeProjectState(runtime.state),
            clips: runtime.state.clips.map((clip) => ({ ...clip })),
            refs_json: serializeRefsState(runtime.refsState),
            references: runtime.refsState.refs.map((ref) => ref ? { ...ref } : null),
            connections: collectConnectionSummary(node),
        },
        final_decode: finalNode ? {
            class_name: FINAL_TARGET,
            node_id: String(finalNode.id),
            settings: collectWidgetValues(finalNode, FINAL_PROJECT_WIDGETS),
            preview: (() => {
                const previewState = finalNode.__h3LivePreview;
                const previewMeta = previewState?.currentPreviewMeta || {};
                const info = previewState?.currentVideoInfo;
                return {
                    available: Boolean(info?.filename),
                    clip_count: Number(previewMeta.clip_count || 0),
                    frame_count: Number(previewMeta.frame_count || 0),
                };
            })(),
        } : null,
    };
}

function setWidgetValue(node, name, value) {
    const widget = getWidget(node, name);
    if (!widget || value === undefined) return false;
    widget.value = value;
    return true;
}

function applyProjectPayload(node, runtime, projectPayload) {
    // A loaded project starts at its first clip, not at the previous offset.
    runtime.resetStripScroll = true;
    const extender = projectPayload?.extender || {};
    const settings = extender?.settings || {};
    if (typeof extender?.node_title === "string" && extender.node_title.trim()) {
        node.title = extender.node_title;
    }
    for (const name of PROJECT_WIDGETS) {
        if (name === "clips_json" || name === "refs_json") continue;
        if (Object.prototype.hasOwnProperty.call(settings, name)) {
            setWidgetValue(node, name, settings[name]);
        }
    }

    const projectMode = String(extender?.generation_mode || settings?.generation_mode || "ref2va") === "fl2va" ? "fl2va" : "ref2va";
    const projectMotion = boolValue(
        Object.prototype.hasOwnProperty.call(extender, "motion_context")
            ? extender.motion_context
            : settings?.motion_context,
        true,
    );
    setWidgetValue(node, "generation_mode", projectMode);
    setWidgetValue(node, "motion_context", projectMotion);

    const savedResolution = extender?.resolution;
    const hasSavedMode =
        Object.prototype.hasOwnProperty.call(settings, "resolution_mode")
        || (savedResolution && Object.prototype.hasOwnProperty.call(savedResolution, "mode"));
    // v14.24 and older .ext projects did not know about automatic resolution.
    // Preserve their exact historical Manual behavior. Newer projects restore
    // the mode that was actually saved instead of forcing every imported cache
    // into Manual.
    const savedMode = hasSavedMode && String(savedResolution?.mode || settings?.resolution_mode || "") === "auto_from_ref"
        ? "auto_from_ref"
        : "manual";
    setWidgetValue(node, "resolution_mode", savedMode);

    const savedManualW = Number(savedResolution?.manual_width || settings?.width || 0);
    const savedManualH = Number(savedResolution?.manual_height || settings?.height || 0);
    rememberManualResolution(node, runtime, savedManualW, savedManualH);
    runtime.resolutionGuide = String(savedResolution?.guide_ref || "");
    runtime.resolutionFallback = Boolean(savedResolution?.fallback);

    const savedW = Number(savedResolution?.resolved_width || 0);
    const savedH = Number(savedResolution?.resolved_height || 0);
    if (savedW > 0 && savedH > 0) {
        runtime.expectedResolution = { width: savedW, height: savedH };
        runtime.resolvedWidth = savedW;
        runtime.resolvedHeight = savedH;
        // The imported cache geometry is authoritative, but its UI mode is not
        // changed. Auto projects therefore reopen as Auto while keeping the
        // exact archived resolved size until the next genuine resolution
        // change. The separate Manual fallback above is left untouched.
        setResolutionMirrorValues(node, runtime, savedW, savedH);
        runtime.resolutionMirrorActive = savedMode === "auto_from_ref" && !runtime.resolutionFallback;
        runtime.projectResolutionLoaded = false;
    }

    const rawRefs =
        extender?.refs_json
        || settings?.refs_json
        || JSON.stringify({ version: 2, refs: extender?.references || [] });
    runtime.refsState = parseRefsState(rawRefs);
    updateRefsHidden(node, runtime);

    const rawClips = String(
        extender?.clips_json
        || settings?.clips_json
        || JSON.stringify({ version: 1, clips: extender?.clips || [] })
    );
    runtime.state = parseState(rawClips);
    runtime.state.motion_context = explicitMotionContextFromStateJson(rawClips) ?? projectMotion;
    activateModeState(runtime.state, projectMode);
    rememberManualResolution(node, runtime, savedManualW, savedManualH);
    // Loading a project mutates the disk cache outside ComfyUI's executor. A
    // one-shot token forces the Extender input hash to change even if every
    // visible setting happens to match the workflow that was previously run.
    runtime.state.load_token = `${Date.now().toString(36)}_${randomSeed().toString(36)}`;
    updateHidden(node, runtime);
    syncModeSpecificNativeWidgets(node, runtime);
    syncResolutionMirror(node, runtime);
    captureNativeWorkflowState(node, runtime);

    const finalSettings = projectPayload?.final_decode?.settings;
    const finalNode = connectedFinalDecode(node);
    if (finalNode && finalSettings && typeof finalSettings === "object") {
        // Older projects predate autosave: loading them keeps it opt-in.
        if (!Object.prototype.hasOwnProperty.call(finalSettings, "auto_save_project")) {
            setWidgetValue(finalNode, "auto_save_project", false);
        }
        if (!Object.prototype.hasOwnProperty.call(finalSettings, "save_individual_clips")) {
            setWidgetValue(finalNode, "save_individual_clips", false);
        }
        if (!Object.prototype.hasOwnProperty.call(finalSettings, "relayvsr_x2")) {
            setWidgetValue(finalNode, "relayvsr_x2", false);
        }
        if (!Object.prototype.hasOwnProperty.call(finalSettings, "relayvsr_detail")) {
            setWidgetValue(finalNode, "relayvsr_detail", 50);
        }
        if (!Object.prototype.hasOwnProperty.call(finalSettings, "face_refine_enabled")) {
            setWidgetValue(finalNode, "face_refine_enabled", false);
        }
        if (!Object.prototype.hasOwnProperty.call(finalSettings, "face_refine_settings")) {
            setWidgetValue(finalNode, "face_refine_settings", "{}");
        }
        for (const name of FINAL_PROJECT_WIDGETS) {
            if (Object.prototype.hasOwnProperty.call(finalSettings, name)) {
                setWidgetValue(finalNode, name, finalSettings[name]);
            }
        }
        finalNode.__h3GlobalSettings?.refresh();
        finalNode.__h3FaceRefine?.refresh();
        finalNode.__h3RelaySettings?.refresh();
        finalNode.graph?.setDirtyCanvas(true, true);
    }

    node.graph?.setDirtyCanvas(true, true);
}

function freshProjectState(runtime) {
    const generationMode = String(runtime?.state?.generation_mode || "ref2va") === "fl2va" ? "fl2va" : "ref2va";
    const motionContext = runtime?.state?.motion_context !== false;
    const ref2vaClips = blankModeClips();
    const fl2vaClips = blankModeClips();
    const activeClips = generationMode === "fl2va" ? fl2vaClips : ref2vaClips;
    return {
        version: 2,
        generation_mode: generationMode,
        motion_context: motionContext,
        causal_lineage: activeClips.map((clip) => String(clip.id)),
        // Force a fresh ComfyUI input hash even when every global widget keeps
        // exactly the same value as the previous project.
        load_token: `${Date.now().toString(36)}_${randomSeed().toString(36)}`,
        prompt_pack_signature: "",
        resume_nonce: "",
        manual_resolution: normalizedManualResolution({
            width: runtime?.manualWidth,
            height: runtime?.manualHeight,
        }),
        continue_existing_video: null,
        clips: activeClips,
        mode_clips: { ref2va: ref2vaClips, fl2va: fl2vaClips },
    };
}

function resetRuntimeForNewProject(node, runtime) {
    if (!node || !runtime) return;
    runtime.resetStripScroll = true;

    runtime.state = freshProjectState(runtime);
    runtime.refsState = emptyRefsState();

    runtime.cachedCount = 0;
    runtime.validatedCount = 0;
    runtime.cachedClipIds = new Set();
    runtime.validatedClipIds = new Set();
    runtime.computedIndices = new Set();
    runtime.computedClipIds = new Set();
    runtime.checkpointActive = false;
    runtime.checkpointInterrupted = false;
    runtime.checkpointSnapshotCount = 0;
    runtime.cacheStateEpoch = Number(runtime.cacheStateEpoch || 0) + 1;
    runtime.cacheStateRestored = true;
    runtime.cacheStateRequestRunning = false;
    runtime.interruptRequested = false;
    runtime.interruptRequestBusy = false;
    runtime.continuitySignatures = new Map();
    runtime.continuitySignatureRequests = new Set();
    runtime.modeValidationState = {};
    runtime.modeValidationOrder = {};

    runtime.pendingRefSlot = -1;
    runtime.pendingFrameClip = -1;
    runtime.pendingFrameKind = "";
    runtime.pendingFrameGuideIndex = -1;

    // Cached/derived resolution belongs to the old project.  Keep the user's
    // global resolution mode, megapixel value and Manual fallback untouched.
    runtime.expectedResolution = null;
    runtime.resolvedWidth = 0;
    runtime.resolvedHeight = 0;
    runtime.resolutionGuide = "";
    runtime.guideSourceWidth = 0;
    runtime.guideSourceHeight = 0;
    runtime.resolutionFallback = false;
    runtime.resolutionMismatch = false;
    runtime.resolutionMirrorActive = false;
    runtime.projectResolutionLoaded = false;
    runtime.resolutionInvalidated = false;

    runtime.projectName = "";
    if (node.properties) delete node.properties.h3_project_name;

    updateRefsHidden(node, runtime);
    updateHidden(node, runtime);
    // Do not touch any native/global widget value here. In Auto mode width and
    // height may still display the last derived mirror until a new reference is
    // loaded; that is preferable to New Project silently changing a setting.
    captureNativeWorkflowState(node, runtime);
}

function projectBusy(runtime) {
    return ["preparing", "sampling", "refining", "complete"].includes(String(runtime?.activePhase || ""));
}

function setProjectButtonsBusy(runtime, busy) {
    if (!runtime) return;
    runtime.projectOperationBusy = Boolean(busy);
    if (runtime.newProjectButton) runtime.newProjectButton.disabled = Boolean(busy);
    if (runtime.saveProjectButton) runtime.saveProjectButton.disabled = Boolean(busy);
    if (runtime.loadProjectButton) runtime.loadProjectButton.disabled = Boolean(busy);
}

async function newProject(node, runtime) {
    if (!node || !runtime) return;
    if (projectBusy(runtime) || runtime.refBusy || runtime.projectOperationBusy) {
        alert("Wait for the current Extender operation to finish before starting a new project.");
        return;
    }
    if (!confirm(
        "Start a new project?\n\n" +
        "This permanently clears the Extender cache and all cached references, removes all prompts, " +
        "and resets the timeline to one empty clip.\n\n" +
        "Global node settings will be kept unchanged."
    )) return;

    setProjectButtonsBusy(runtime, true);
    runtime.statusText = "Starting new project…";
    render(node, runtime);
    try {
        const response = await fetch(api.apiURL("/h3_extender/project/new"), {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ owner_id: String(node.id) }),
        });
        const payload = await response.json().catch(() => ({}));
        if (!response.ok || !payload?.ok) {
            throw new Error(payload?.error || `New Project failed (${response.status}).`);
        }

        resetRuntimeForNewProject(node, runtime);
        runtime.statusText = payload?.cleanup_pending
            ? "New project ready | active cache cleared (old locked files pending OS cleanup)"
            : "New project ready | cache cleared";
        render(node, runtime);
        syncDomHeight(node, runtime, false);
        node.graph?.setDirtyCanvas(true, true);

        window.dispatchEvent(new CustomEvent("h3-extender-new-project", {
            detail: { owner_id: String(node.id) },
        }));
    } catch (error) {
        runtime.statusText = "New Project failed";
        render(node, runtime);
        alert(String(error?.message || error));
    } finally {
        setProjectButtonsBusy(runtime, false);
        render(node, runtime);
    }
}

async function saveProject(node, runtime) {
    if (!node || !runtime) return;
    if (projectBusy(runtime)) {
        alert("Wait for the current clip generation to finish before saving the project.");
        return;
    }
    if (runtime.resolutionInvalidated) {
        alert(
            "The resolution has changed and the previous cache is no longer compatible. " +
            "Queue the Extender once to start the new-resolution cache before saving the project."
        );
        return;
    }

    const suggested = runtime.projectName || "MiniMax_H3_Project";
    // ComfyUI Desktop/Electron does not support window.prompt(). Use the
    // frontend dialog API; retain the browser fallback for older frontends.
    const nativePrompt = app.extensionManager?.dialog?.prompt;
    let requested;
    if (typeof nativePrompt === "function") {
        requested = await nativePrompt.call(app.extensionManager.dialog, {
            title: "Save Project",
            message: "Project name (.ext)",
            defaultValue: suggested,
        });
    } else {
        requested = window.prompt("Project name (.ext)", suggested);
    }
    if (requested == null) return;
    const projectName = String(requested || suggested).trim() || suggested;

    setProjectButtonsBusy(runtime, true);
    runtime.statusText = "Saving project…";
    render(node, runtime);
    try {
        const response = await fetch(api.apiURL("/h3_extender/project/prepare_save"), {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                owner_id: String(node.id),
                project_name: projectName,
                project: collectProjectPayload(node, runtime),
            }),
        });
        const payload = await response.json().catch(() => ({}));
        if (!response.ok || !payload?.ok || !payload?.token) {
            throw new Error(payload?.error || `Save Project failed (${response.status}).`);
        }

        runtime.projectName = String(payload.filename || projectName).replace(/\.ext$/i, "");
        node.properties = node.properties || {};
        node.properties.h3_project_name = runtime.projectName;
        runtime.statusText = `Project ready: ${payload.filename || projectName} | refs ${Number(payload?.references?.count ?? refCount(runtime))} embedded`;
        render(node, runtime);

        // Do not fetch the archive into a JS Blob: .ext files may be many GB.
        // A normal browser download streams it directly from the backend.
        const a = document.createElement("a");
        a.href = api.apiURL(
            "/h3_extender/project/download?token=" + encodeURIComponent(String(payload.token))
        );
        a.download = String(payload.filename || `${runtime.projectName}.ext`);
        a.style.display = "none";
        document.body.appendChild(a);
        a.click();
        setTimeout(() => a.remove(), 0);
    } catch (error) {
        runtime.statusText = "Save Project failed";
        render(node, runtime);
        alert(String(error?.message || error));
    } finally {
        setProjectButtonsBusy(runtime, false);
        render(node, runtime);
    }
}

async function loadProjectFile(node, runtime, file) {
    if (!node || !runtime || !file) return;
    if (projectBusy(runtime)) {
        alert("Wait for the current clip generation to finish before loading a project.");
        return;
    }
    if (!confirm(
        "Load this .ext project?\n\nThe current Extender cache, image references and project settings will be replaced."
    )) return;

    setProjectButtonsBusy(runtime, true);
    runtime.statusText = `Loading ${file.name}…`;
    render(node, runtime);
    try {
        const form = new FormData();
        form.append("owner_id", String(node.id));
        form.append("project_file", file, file.name);
        const response = await fetch(api.apiURL("/h3_extender/project/load"), {
            method: "POST",
            body: form,
        });
        const payload = await response.json().catch(() => ({}));
        if (!response.ok || !payload?.ok) {
            throw new Error(payload?.error || `Load Project failed (${response.status}).`);
        }

        const loadedProjectClip0 = projectContinueVideoDescriptor(payload.project || {});
        const detachedExternalClip0 = Boolean(loadedProjectClip0)
            && disconnectContinueVideoForProjectLoad(node, runtime);

        applyProjectPayload(node, runtime, payload.project || {});
        runtime.continueVideoPreviewMeta = loadedProjectClip0;
        runtime.continueVideoWorkingMeta = null;
        runtime.cachedCount = Number(payload?.cache?.cached_count || 0);
        runtime.validatedCount = Number(payload?.cache?.validated_count || 0);
        runtime.cachedClipIds = new Set(Array.isArray(payload?.cache?.cached_clip_ids) ? payload.cache.cached_clip_ids.map(String) : []);
        runtime.validatedClipIds = new Set(Array.isArray(payload?.cache?.validated_clip_ids) ? payload.cache.validated_clip_ids.map(String) : []);
        runtime.computedIndices = new Set(
            Array.isArray(payload?.cache?.computed_indices)
                ? payload.cache.computed_indices.map((value) => Number(value)).filter((value) => Number.isInteger(value) && value >= 0)
                : []
        );
        runtime.computedClipIds = new Set(
            Array.isArray(payload?.cache?.computed_clip_ids) ? payload.cache.computed_clip_ids.map(String) : []
        );
        runtime.checkpointActive = Boolean(payload?.cache?.checkpoint_active);
        runtime.checkpointInterrupted = Boolean(payload?.cache?.checkpoint_interrupted);
        runtime.checkpointSnapshotCount = Number(payload?.cache?.checkpoint_snapshot_count || 0);
        runtime.continuitySignatures = new Map(
            Object.entries(payload?.cache?.continuity_signatures || {}).map(([key, value]) => [String(key), String(value || "")]).filter(([, value]) => Boolean(value))
        );
        const loadedW = Number(payload?.cache?.resolved_width || runtime.expectedResolution?.width || 0);
        const loadedH = Number(payload?.cache?.resolved_height || runtime.expectedResolution?.height || 0);
        if (loadedW > 0 && loadedH > 0) {
            runtime.expectedResolution = { width: loadedW, height: loadedH };
            runtime.resolvedWidth = loadedW;
            runtime.resolvedHeight = loadedH;
            // applyProjectPayload already restored the saved Auto/Manual mode
            // and the independent Manual fallback. Only mirror the exact cache
            // geometry returned by the backend here; never force Auto projects
            // back to Manual.
            setResolutionMirrorValues(node, runtime, loadedW, loadedH);
            const loadedMode = String(getWidget(node, "resolution_mode")?.value || "manual");
            runtime.resolutionMirrorActive = loadedMode === "auto_from_ref" && !runtime.resolutionFallback;
            runtime.projectResolutionLoaded = false;
            runtime.resolutionInvalidated = false;
        }
        runtime.cacheStateRestored = true;
        runtime.projectName = String(payload.project_name || file.name).replace(/\.ext$/i, "");
        node.properties = node.properties || {};
        node.properties.h3_project_name = runtime.projectName;
        const resolutionText = loadedW > 0 && loadedH > 0 ? ` | ${loadedW}x${loadedH}` : "";
        runtime.statusText =
            `Loaded ${runtime.projectName}${resolutionText} | refs ${refCount(runtime)} | cached ${runtime.cachedCount}/${runtime.state.clips.length} | ` +
            `validated ${runtime.validatedCount}` +
            (detachedExternalClip0 ? " | project Clip 0 restored; external VIDEO disconnected" : "");
        render(node, runtime);
        syncDomHeight(node, runtime, false);

        // Final Decode / Preview can rebuild the full preview from decoded blobs
        // already inside the imported cache, with no sampler or VAE execution.
        // Pass the imported mode explicitly. During Nodes 2.0 restore the hidden
        // native combo can transiently expose its Ref2VA schema default; Final
        // Decode must restore the cache that belongs to the project just loaded.
        window.dispatchEvent(new CustomEvent("h3-extender-project-loaded", {
            detail: {
                owner_id: String(node.id),
                generation_mode: runtime.state?.generation_mode === "fl2va" ? "fl2va" : "ref2va",
                motion_context: runtime.state?.motion_context !== false,
            },
        }));
    } catch (error) {
        runtime.statusText = "Load Project failed";
        render(node, runtime);
        alert(String(error?.message || error));
    } finally {
        setProjectButtonsBusy(runtime, false);
        render(node, runtime);
    }
}

function makeFieldLabel(text) {
    const label = document.createElement("div");
    label.textContent = text;
    label.style.fontSize = "11px";
    label.style.opacity = "0.72";
    label.style.margin = "5px 0 3px";
    return label;
}

function makeNumberInput(value, min, max, step) {
    const input = document.createElement("input");
    input.type = "number";
    input.value = String(value);
    input.min = String(min);
    input.max = String(max);
    input.step = String(step);
    input.style.width = "100%";
    input.style.boxSizing = "border-box";
    input.style.background = "rgba(0,0,0,.25)";
    input.style.border = "1px solid rgba(255,255,255,.15)";
    input.style.color = "inherit";
    input.style.borderRadius = "5px";
    input.style.padding = "5px 7px";
    return input;
}

function renderReferences(node, runtime) {
    const row = runtime?.refsRow;
    if (!row) return;
    // removeReference() redraws this strip directly, outside render().
    const rowScroll = captureStripScroll(row);
    row.replaceChildren();

    const refs = runtime.refsState?.refs || [];
    const locallyReservedPictures = localSlotReservations(runtime, "picture");

    for (let index = 0; index < MAX_IMAGE_REFS; index++) {
        const ref = refs[index] || null;
        const logicalSlot = index + 1;
        const reservedByLocal = locallyReservedPictures.has(logicalSlot);
        const slot = document.createElement("div");
        // Fill the whole available node width with nine equal reference slots.
        // REF_SLOT_WIDTH is a hard minimum for each slot, not for the node.
        // The node itself may shrink well below the combined strip width; once
        // that happens this row owns the horizontal overflow and exposes its scrollbar.
        slot.style.flex = "1 1 0px";
        slot.style.minWidth = `${REF_SLOT_WIDTH}px`;
        slot.style.boxSizing = "border-box";
        slot.style.position = "relative";

        const load = document.createElement("button");
        load.textContent = reservedByLocal && !ref
            ? `Ref ${logicalSlot} — Local`
            : (ref ? `Replace Ref ${logicalSlot}` : `Load Ref ${logicalSlot}`);
        load.title = reservedByLocal
            ? `Picture ${logicalSlot} is reserved by one or more clip-local references`
            : (ref
                ? `Replace Ref ${logicalSlot}: ${ref.original_name || "reference"}`
                : `Load image reference ${logicalSlot}`);
        load.style.width = "100%";
        load.style.height = "23px";
        load.style.padding = "2px 4px";
        load.style.fontSize = "10px";
        load.disabled = Boolean(
            reservedByLocal || runtime.refBusy || runtime.projectOperationBusy || projectBusy(runtime)
        );
        if (reservedByLocal) {
            load.style.opacity = ".38";
            load.style.cursor = "not-allowed";
        }
        load.addEventListener("click", (event) => {
            event.preventDefault();
            if (load.disabled) return;
            runtime.pendingRefSlot = index;
            runtime.refFileInput?.click();
        });
        slot.appendChild(load);

        const thumb = document.createElement("div");
        thumb.style.marginTop = "2px";
        thumb.style.width = "100%";
        thumb.style.height = `${REF_THUMB_HEIGHT}px`;
        thumb.style.boxSizing = "border-box";
        thumb.style.border = "1px solid rgba(255,255,255,.15)";
        thumb.style.borderRadius = "6px";
        thumb.style.background = "rgba(0,0,0,.24)";
        thumb.style.display = "flex";
        thumb.style.alignItems = "center";
        thumb.style.justifyContent = "center";
        thumb.style.position = "relative";
        thumb.style.overflow = "hidden";

        if (ref) {
            const img = document.createElement("img");
            img.src = refImageUrl(ref);
            img.alt = ref.original_name || `Ref ${index + 1}`;
            img.title = `${ref.original_name || `Ref ${index + 1}`} — double-click to edit`;
            img.style.width = "100%";
            img.style.height = "100%";
            img.style.objectFit = "contain";
            img.style.cursor = "pointer";
            img.draggable = false;
            img.addEventListener("dblclick", (event) => {
                event.preventDefault();
                event.stopPropagation();
                openReferenceEditor(node, runtime, index, ref);
            });
            thumb.appendChild(img);

            const remove = document.createElement("button");
            remove.textContent = "×";
            remove.title = `Remove Ref ${index + 1}`;
            remove.style.position = "absolute";
            remove.style.top = "3px";
            remove.style.right = "3px";
            remove.style.width = "20px";
            remove.style.height = "20px";
            remove.style.minWidth = "20px";
            remove.style.padding = "0";
            remove.style.lineHeight = "16px";
            remove.style.borderRadius = "10px";
            remove.style.background = "rgba(0,0,0,.68)";
            remove.disabled = Boolean(runtime.refBusy || runtime.projectOperationBusy || projectBusy(runtime));
            remove.addEventListener("click", (event) => {
                event.preventDefault();
                event.stopPropagation();
                removeReference(node, runtime, index);
            });
            thumb.appendChild(remove);
        } else {
            const empty = document.createElement("span");
            empty.textContent = reservedByLocal ? "LOCAL" : "+";
            empty.style.fontSize = reservedByLocal ? "10px" : "24px";
            empty.style.fontWeight = reservedByLocal ? "700" : "400";
            empty.style.letterSpacing = reservedByLocal ? ".06em" : "normal";
            empty.style.opacity = reservedByLocal ? ".38" : ".55";
            thumb.style.opacity = reservedByLocal ? ".5" : "1";
            thumb.style.borderStyle = reservedByLocal ? "dashed" : "solid";
            thumb.appendChild(empty);
        }
        slot.appendChild(thumb);

        // Global-reference drag & drop is intentionally only another entry point
        // into uploadReference(): one native image file from the operating system
        // onto one explicit slot. No slot remapping or alternate ref logic exists.
        const resetDropHighlight = () => {
            thumb.style.borderColor = "rgba(255,255,255,.15)";
            thumb.style.background = "rgba(0,0,0,.24)";
        };
        slot.addEventListener("dragover", (event) => {
            // Firefox does not necessarily expose dataTransfer.files until drop.
            // Accept the native Files payload here so the browser cannot navigate
            // away from ComfyUI when the user releases the image over the slot.
            if (!hasSystemFileDragPayload(event)) return;
            event.preventDefault();
            event.stopPropagation();
            if (load.disabled) return;
            if (event.dataTransfer) event.dataTransfer.dropEffect = "copy";
            thumb.style.borderColor = "rgba(150,205,255,.95)";
            thumb.style.background = "rgba(70,120,175,.22)";
        });
        slot.addEventListener("dragleave", (event) => {
            if (event.relatedTarget && slot.contains?.(event.relatedTarget)) return;
            resetDropHighlight();
        });
        slot.addEventListener("drop", async (event) => {
            if (!hasSystemFileDragPayload(event)) return;
            // Always consume an operating-system file drop over a Global Ref slot.
            // Validation still happens below, so multi-file/non-image drops do
            // nothing instead of triggering the browser's native file navigation.
            event.preventDefault();
            event.stopPropagation();
            resetDropHighlight();
            if (load.disabled) return;
            const file = singleSystemImageFileFromDropEvent(event);
            if (!file) return;
            await uploadReference(node, runtime, index, file);
        });

        const meta = document.createElement("div");
        meta.style.marginTop = "1px";
        meta.style.fontSize = "9px";
        meta.style.lineHeight = "9px";
        meta.style.opacity = ".6";
        meta.style.textAlign = "center";
        meta.style.whiteSpace = "nowrap";
        meta.style.overflow = "hidden";
        meta.style.textOverflow = "ellipsis";
        meta.textContent = reservedByLocal && !ref
            ? "local slot"
            : (ref && ref.width > 0 && ref.height > 0
                ? `${Math.trunc(ref.width)}×${Math.trunc(ref.height)}`
                : "empty");
        meta.title = ref?.original_name || "";
        slot.appendChild(meta);

        row.appendChild(slot);
    }
    restoreStripScroll(row, rowScroll);
}



function fl2vaPreviousFrameUrl(node, runtime, previousClipId) {
    const clipId = String(previousClipId || "");
    const params = new URLSearchParams();
    params.set("owner_id", String(node?.id ?? ""));
    params.set("clip_id", clipId);
    // A known content signature gives the PNG a stable immutable URL. While the
    // Final Decode has not produced metadata yet, use one stable revalidated URL
    // instead of Date.now() cache-busting every UI render.
    const signature = String(runtime?.continuitySignatures?.get(clipId) || "current");
    params.set("v", signature);
    return api.apiURL("/h3_extender/fl2va/last_frame?" + params.toString());
}

async function refreshFl2vaContinuitySignature(node, runtime, clipId) {
    clipId = String(clipId || "");
    if (!clipId || !runtime || runtime.continuitySignatures?.has(clipId)) return;
    if (runtime.continuitySignatureRequests?.has(clipId)) return;
    runtime.continuitySignatureRequests?.add(clipId);
    try {
        const params = new URLSearchParams();
        params.set("owner_id", String(node?.id ?? ""));
        params.set("clip_id", clipId);
        const response = await fetch(
            api.apiURL("/h3_extender/fl2va/continuity_meta?" + params.toString()),
            { cache: "no-store" },
        );
        if (!response.ok) return;
        const payload = await response.json().catch(() => ({}));
        const signature = String(payload?.signature || "");
        if (payload?.found && signature) {
            runtime.continuitySignatures.set(clipId, signature);
            render(node, runtime);
        }
    } catch (_) {
        // The sidecar may legitimately not exist until Final Decode has run.
    } finally {
        runtime.continuitySignatureRequests?.delete(clipId);
    }
}

function fl2vaPreviousDependentIndices(state, startIndex) {
    const clips = state?.clips || [];
    const start = Math.max(0, Number(startIndex) || 0);
    const out = [];
    for (let i = start + 1; i < clips.length; i++) {
        if (String(clips[i]?.first_source || "manual") !== "previous_clip") break;
        out.push(i);
    }
    return out;
}

function invalidateFl2vaPlanAndFollowers(runtime, startIndex, includeStart = true) {
    const clips = runtime?.state?.clips || [];
    let i = Math.max(0, Number(startIndex) || 0);
    if (!includeStart) i += 1;
    let touched = 0;
    for (; i < clips.length; i++) {
        if (i > startIndex && String(clips[i]?.first_source || "manual") !== "previous_clip") break;
        const clip = clips[i];
        clip.validated = false;
        runtime.validatedClipIds?.delete(String(clip.id));
        runtime.cachedClipIds?.delete(String(clip.id));
        runtime.continuitySignatures?.delete(String(clip.id));
        touched++;
    }
    if (touched) {
        runtime.validatedCount = runtime.validatedClipIds?.size || 0;
        runtime.cachedCount = runtime.cachedClipIds?.size || 0;
    }
    return touched;
}

function healFirstPlanPreviousSource(runtime) {
    const first = runtime?.state?.clips?.[0];
    if (!first || String(first.first_source || "manual") !== "previous_clip") return false;
    first.first_source = "manual";
    first.validated = false;
    runtime.validatedClipIds?.delete(String(first.id));
    runtime.cachedClipIds?.delete(String(first.id));
    return true;
}

function renderFl2vaFrames(node, runtime) {
    const row = runtime?.refsRow;
    if (!row) return;
    row.replaceChildren();

    // Keep the FL2VA keyframes horizontally aligned with the clip cards below.
    // One fixed-width group represents one card, and the First/Last thumbnails
    // are centered inside that group. The cards use the same CARD_WIDTH and 9px
    // inter-card gap, so scrolling the media strip reads naturally as a plan row.
    for (let clipIndex = 0; clipIndex < (runtime.state?.clips || []).length; clipIndex++) {
        const clip = runtime.state.clips[clipIndex];
        const group = document.createElement("div");
        group.style.flex = `0 0 ${CARD_WIDTH}px`;
        group.style.width = `${CARD_WIDTH}px`;
        group.style.minWidth = `${CARD_WIDTH}px`;
        group.style.boxSizing = "border-box";
        group.style.display = "flex";
        group.style.justifyContent = "center";
        group.style.alignItems = "flex-start";
        group.style.gap = "7px";

        for (const kind of ["first", "last"]) {
            const key = `${kind}_frame`;
            const label = kind === "first" ? "First" : "Last";
            const ref = normalizeRefDescriptor(clip?.[key]);
            clip[key] = ref;

            const slot = document.createElement("div");
            slot.style.flex = `0 0 ${FL2VA_FRAME_SLOT_WIDTH}px`;
            slot.style.width = `${FL2VA_FRAME_SLOT_WIDTH}px`;
            slot.style.minWidth = `${FL2VA_FRAME_SLOT_WIDTH}px`;
            slot.style.boxSizing = "border-box";
            slot.style.position = "relative";

            const usingPrevious = kind === "first" && clipIndex > 0 && String(clip.first_source || "manual") === "previous_clip";
            const controls = document.createElement("div");
            controls.style.display = "flex";
            controls.style.gap = "3px";
            controls.style.width = "100%";

            const load = document.createElement("button");
            load.textContent = usingPrevious
                ? "Manual"
                : (ref ? `Replace ${label}` : `Load ${label}`);
            load.title = usingPrevious
                ? `Load a manual Clip ${clipIndex + 1} First frame and leave Previous mode`
                : (ref
                    ? `Replace Clip ${clipIndex + 1} ${label} frame: ${ref.original_name || "keyframe"}`
                    : `Load Clip ${clipIndex + 1} ${label} frame`);
            load.style.flex = "1 1 0";
            load.style.minWidth = "0";
            load.style.height = "23px";
            load.style.padding = "2px 4px";
            load.style.fontSize = "10px";
            load.disabled = Boolean(runtime.refBusy || runtime.projectOperationBusy || projectBusy(runtime));
            load.addEventListener("click", (event) => {
                event.preventDefault();
                if (load.disabled) return;
                runtime.pendingFrameClip = clipIndex;
                runtime.pendingFrameKind = kind;
                runtime.frameFileInput?.click();
            });
            controls.appendChild(load);

            if (kind === "first") {
                const previous = document.createElement("button");
                previous.type = "button";
                previous.textContent = "⛓ Prev";
                previous.title = clipIndex === 0
                    ? "The first FL2VA plan has no previous generated frame"
                    : (usingPrevious
                        ? `Use the manual First frame instead of Clip ${clipIndex} selected pre-end continuity frame`
                        : `Use Clip ${clipIndex} selected pre-end continuity frame as this plan's First frame`);
                previous.style.flex = "0 0 49px";
                previous.style.width = "49px";
                previous.style.height = "23px";
                previous.style.padding = "2px";
                previous.style.fontSize = "9px";
                previous.style.fontWeight = usingPrevious ? "700" : "400";
                previous.style.background = usingPrevious ? "rgba(70,150,230,.42)" : "";
                previous.disabled = clipIndex === 0 || Boolean(runtime.refBusy || runtime.projectOperationBusy || projectBusy(runtime));
                previous.addEventListener("click", (event) => {
                    event.preventDefault();
                    event.stopPropagation();
                    if (previous.disabled) return;
                    clip.first_source = usingPrevious ? "manual" : "previous_clip";
                    invalidateFl2vaPlanAndFollowers(runtime, clipIndex, true);
                    runtime.statusText = clip.first_source === "previous_clip"
                        ? `Clip ${clipIndex + 1} First → continuity frame of Clip ${clipIndex}`
                        : `Clip ${clipIndex + 1} First → manual`;
                    updateHidden(node, runtime);
                    render(node, runtime);
                });
                controls.appendChild(previous);
            }
            slot.appendChild(controls);

            const thumb = document.createElement("div");
            thumb.style.marginTop = "2px";
            thumb.style.width = "100%";
            thumb.style.height = `${REF_THUMB_HEIGHT}px`;
            thumb.style.boxSizing = "border-box";
            thumb.style.border = "1px solid rgba(255,255,255,.15)";
            thumb.style.borderRadius = "6px";
            thumb.style.background = "rgba(0,0,0,.24)";
            thumb.style.display = "flex";
            thumb.style.alignItems = "center";
            thumb.style.justifyContent = "center";
            thumb.style.position = "relative";
            thumb.style.overflow = "hidden";

            if (usingPrevious) {
                const fallback = document.createElement("div");
                fallback.textContent = `⛓ C${clipIndex} end`;
                fallback.style.fontSize = "11px";
                fallback.style.fontWeight = "700";
                fallback.style.opacity = ".72";
                fallback.style.textAlign = "center";
                fallback.style.padding = "4px";
                thumb.appendChild(fallback);

                const img = document.createElement("img");
                const previousClipId = String(runtime.state.clips[clipIndex - 1]?.id || "");
                void refreshFl2vaContinuitySignature(node, runtime, previousClipId);
                img.src = fl2vaPreviousFrameUrl(node, runtime, previousClipId);
                img.alt = `Selected pre-end continuity frame of Clip ${clipIndex}`;
                img.title = `Selected pre-end continuity frame of Clip ${clipIndex} — used automatically as this First frame`;
                img.style.position = "absolute";
                img.style.inset = "0";
                img.style.width = "100%";
                img.style.height = "100%";
                img.style.objectFit = "contain";
                img.draggable = false;
                img.addEventListener("load", () => { fallback.style.display = "none"; });
                img.addEventListener("error", () => { img.remove(); fallback.style.display = "block"; });
                thumb.appendChild(img);
            } else if (ref) {
                const img = document.createElement("img");
                img.src = refImageUrl(ref);
                img.alt = ref.original_name || `Clip ${clipIndex + 1} ${label} frame`;
                img.title = `${ref.original_name || `Clip ${clipIndex + 1} ${label} frame`} — double-click to edit`;
                img.style.width = "100%";
                img.style.height = "100%";
                img.style.objectFit = "contain";
                img.style.cursor = "pointer";
                img.draggable = false;
                img.addEventListener("dblclick", (event) => {
                    event.preventDefault();
                    event.stopPropagation();
                    openReferenceEditor(node, runtime, -1, ref, { clipIndex, kind });
                });
                thumb.appendChild(img);

                const remove = document.createElement("button");
                remove.textContent = "×";
                remove.title = `Remove Clip ${clipIndex + 1} ${label} frame`;
                remove.style.position = "absolute";
                remove.style.top = "3px";
                remove.style.right = "3px";
                remove.style.width = "20px";
                remove.style.height = "20px";
                remove.style.minWidth = "20px";
                remove.style.padding = "0";
                remove.style.lineHeight = "16px";
                remove.style.borderRadius = "10px";
                remove.style.background = "rgba(0,0,0,.68)";
                remove.disabled = Boolean(runtime.refBusy || runtime.projectOperationBusy || projectBusy(runtime));
                remove.addEventListener("click", (event) => {
                    event.preventDefault();
                    event.stopPropagation();
                    if (remove.disabled) return;
                    removeClipFrame(node, runtime, clipIndex, kind);
                });
                thumb.appendChild(remove);
            } else {
                const empty = document.createElement("div");
                empty.textContent = "+";
                empty.style.fontSize = "24px";
                empty.style.opacity = ".55";
                thumb.appendChild(empty);
            }
            slot.appendChild(thumb);

            // FL2VA First/Last drag & drop is only another entry point into
            // uploadClipFrame(): one native image file from the operating system
            // onto one explicit First/Last slot. Guides and internal ComfyUI drags
            // remain unchanged and unsupported here.
            const resetDropHighlight = () => {
                thumb.style.borderColor = "rgba(255,255,255,.15)";
                thumb.style.background = "rgba(0,0,0,.24)";
            };
            slot.addEventListener("dragover", (event) => {
                // Firefox may keep dataTransfer.files empty until drop; the Files
                // type is enough to consume the native drag and prevent navigation.
                if (!hasSystemFileDragPayload(event)) return;
                event.preventDefault();
                event.stopPropagation();
                if (load.disabled) return;
                if (event.dataTransfer) event.dataTransfer.dropEffect = "copy";
                thumb.style.borderColor = "rgba(150,205,255,.95)";
                thumb.style.background = "rgba(70,120,175,.22)";
            });
            slot.addEventListener("dragleave", (event) => {
                if (event.relatedTarget && slot.contains?.(event.relatedTarget)) return;
                resetDropHighlight();
            });
            slot.addEventListener("drop", async (event) => {
                if (!hasSystemFileDragPayload(event)) return;
                event.preventDefault();
                event.stopPropagation();
                resetDropHighlight();
                if (load.disabled) return;
                const file = singleSystemImageFileFromDropEvent(event);
                if (!file) return;
                await uploadClipFrame(node, runtime, clipIndex, kind, file);
            });

            const meta = document.createElement("div");
            meta.style.marginTop = "1px";
            meta.style.fontSize = "9px";
            meta.style.lineHeight = "9px";
            meta.style.opacity = ".6";
            meta.style.textAlign = "center";
            meta.style.whiteSpace = "nowrap";
            meta.style.overflow = "hidden";
            meta.style.textOverflow = "ellipsis";
            meta.textContent = usingPrevious
                ? `← C${clipIndex} continuity`
                : (ref && ref.width > 0 && ref.height > 0
                    ? `${Math.trunc(ref.width)}×${Math.trunc(ref.height)}`
                    : "empty");
            meta.title = usingPrevious
                ? `Selected pre-end continuity frame of Clip ${clipIndex}`
                : (ref?.original_name || "");
            slot.appendChild(meta);

            group.appendChild(slot);
        }
        row.appendChild(group);
    }
}


function syncFl2vaHorizontalScroll(runtime) {
    if (!runtime?.refsRow || !runtime?.cards) return;
    if (runtime.state?.generation_mode !== "fl2va") return;

    // The clip cards are the single horizontal-scroll owner in FL2VA.
    // First/Last is a passive aligned strip: programmatic scroll only.
    const left = Number(runtime.cards.scrollLeft) || 0;
    if (Math.abs((Number(runtime.refsRow.scrollLeft) || 0) - left) < 0.5) return;
    runtime.refsRow.scrollLeft = left;
}

// The clip strip and the media strip are rebuilt with replaceChildren().
// Emptying a scroller lets the browser clamp its offset back to zero, so keep
// each strip's viewport across the rebuild. Restore instantly: the clip strip
// uses CSS smooth scrolling, which would otherwise animate from the start.
function captureStripScroll(row) {
    if (!row) return null;
    return { left: Number(row.scrollLeft) || 0, top: Number(row.scrollTop) || 0 };
}

function restoreStripScroll(row, saved) {
    if (!row || !saved) return;
    if (typeof row.scrollTo === "function") {
        row.scrollTo({ left: saved.left, top: saved.top, behavior: "instant" });
    } else {
        row.scrollLeft = saved.left;
        row.scrollTop = saved.top;
    }
}

// Add Clip and the active-card follow are smooth programmatic scrolls. An
// instant restore during render() aborts such an animation, so the pending
// destination is resumed after the rebuild. Direct user input on the strip
// cancels it, and it expires on its own.
const CARD_NAVIGATION_MS = 1500;

function navigateCards(runtime, left) {
    const cards = runtime?.cards;
    if (!cards) return;
    runtime.cardsNavigation = {
        left: Math.max(0, Number(left) || 0),
        expires: Date.now() + CARD_NAVIGATION_MS,
    };
    cards.scrollTo({ left: runtime.cardsNavigation.left, behavior: "smooth" });
}

function resumeCardNavigation(runtime) {
    const cards = runtime?.cards;
    const navigation = runtime?.cardsNavigation;
    if (!cards || !navigation) return;
    const maxLeft = Math.max(0, (Number(cards.scrollWidth) || 0) - (Number(cards.clientWidth) || 0));
    const target = Math.min(navigation.left, maxLeft);
    if (Date.now() > navigation.expires || Math.abs((Number(cards.scrollLeft) || 0) - target) < 1) {
        runtime.cardsNavigation = null;
        return;
    }
    cards.scrollTo({ left: target, behavior: "smooth" });
}

function renderMediaStrip(node, runtime, fl2vaMode) {
    if (runtime?.refsHeader) {
        runtime.refsHeader.textContent = fl2vaMode
            ? "FL2VA FIRST / LAST FRAMES — per-clip IMAGE GUIDES are inside each card"
            : "REFERENCE IMAGES — double-click a thumbnail to edit";
    }
    if (runtime?.refsRow) {
        runtime.refsRow.style.gap = fl2vaMode ? "9px" : "7px";
        // FL2VA uses a single scrollbar: the clip-card row. Hiding overflow
        // here still allows scrollLeft to be driven programmatically, while
        // preventing a second scrollbar and reciprocal scroll-event flicker.
        runtime.refsRow.style.overflowX = fl2vaMode ? "hidden" : "auto";
        runtime.refsRow.style.scrollbarGutter = fl2vaMode ? "auto" : "stable";
    }
    if (fl2vaMode) {
        renderFl2vaFrames(node, runtime);
        // First/Last groups and clip cards represent the same FL2VA plans. Keep
        // their horizontal position locked even after rerenders/mode switches.
        if (runtime?.refsRow && runtime?.cards) {
            runtime.refsRow.scrollLeft = runtime.cards.scrollLeft;
        }
    } else {
        renderReferences(node, runtime);
    }
}

function capturePromptUiState(runtime) {
    const cards = runtime?.cards;
    if (!cards?.querySelectorAll) return;

    const prompts = Array.from(cards.querySelectorAll("textarea[data-h3-prompt-clip-id]"));
    if (!prompts.length) return;

    if (!runtime.promptUiState?.set || !runtime.promptUiState?.get) runtime.promptUiState = new Map();
    const active = document.activeElement;

    for (const prompt of prompts) {
        const clipId = String(prompt?.dataset?.h3PromptClipId || "");
        if (!clipId) continue;

        let selectionStart = null;
        let selectionEnd = null;
        let selectionDirection = "none";
        try {
            selectionStart = Number.isInteger(prompt.selectionStart) ? prompt.selectionStart : null;
            selectionEnd = Number.isInteger(prompt.selectionEnd) ? prompt.selectionEnd : null;
            selectionDirection = String(prompt.selectionDirection || "none");
        } catch (_) {}

        runtime.promptUiState.set(clipId, {
            scrollTop: Number(prompt.scrollTop) || 0,
            scrollLeft: Number(prompt.scrollLeft) || 0,
            selectionStart,
            selectionEnd,
            selectionDirection,
            focused: active === prompt,
        });
    }

}

function restorePromptUiState(prompt, runtime, clipId) {
    const saved = runtime?.promptUiState?.get?.(String(clipId || ""));
    if (!saved || !prompt) return;

    // Restoring DOM focus during a Legacy LiteGraph layout pass can interfere
    // with ComfyUI's DOM-widget width calculation (notably when the sidebar
    // opens/closes). Preserve focus only in Nodes 2.0; Legacy still restores
    // the caret/selection and textarea-local scroll without forcing focus.
    if (saved.focused && domWidgetRenderMode(runtime?.root) === "nodes2") {
        try {
            prompt.focus({ preventScroll: true });
        } catch (_) {
            try { prompt.focus(); } catch (_) {}
        }
    }

    if (Number.isInteger(saved.selectionStart) && Number.isInteger(saved.selectionEnd)) {
        try {
            prompt.setSelectionRange(
                saved.selectionStart,
                saved.selectionEnd,
                saved.selectionDirection || "none",
            );
        } catch (_) {}
    }

    // focus()/setSelectionRange() may scroll a textarea to the caret in some
    // browsers, so restore the user's viewport last.
    prompt.scrollTop = Math.max(0, Number(saved.scrollTop) || 0);
    prompt.scrollLeft = Math.max(0, Number(saved.scrollLeft) || 0);
}

function render(node, runtime) {
    const { state, cards, counter, status } = runtime;
    // Keep the strip viewports across the rebuild, except after a project
    // load, New Project or a REF2VA/FL2VA switch, which start at clip 1.
    const resetStripScroll = Boolean(runtime.resetStripScroll);
    runtime.resetStripScroll = false;
    if (resetStripScroll) runtime.cardsNavigation = null;
    const cardsScroll = resetStripScroll ? { left: 0, top: 0 } : captureStripScroll(cards);
    // render() rebuilds every card. Capture textarea-local UI state first so
    // long prompts do not jump back to the top after progress/status updates.
    capturePromptUiState(runtime);
    cards.replaceChildren();

    const fl2vaMode = state.generation_mode === "fl2va";
    const independentRef2va = ref2vaIndependentMode(state);
    const randomAccess = fl2vaMode || independentRef2va;
    syncModeSpecificNativeWidgets(node, runtime);
    renderMediaStrip(node, runtime, fl2vaMode);
    if (runtime.modeButton) {
        runtime.modeButton.textContent = fl2vaMode ? "MODE: FL2VA" : "MODE: REF2VA";
    }
    if (runtime.motionButton) {
        runtime.motionButton.style.display = fl2vaMode ? "none" : "inline-block";
        runtime.motionButton.textContent = state.motion_context === false ? "MOTION: OFF" : "MOTION: ON";
        runtime.motionButton.title = state.motion_context === false
            ? "Independent Ref2VA clips: no Motion Context; reruns and edits stay targeted"
            : "Causal Ref2VA chain: each clip receives Motion Context from the previous clip";
    }
    const refineOn = boolValue(runtime.refineEnabledWidget?.value, false);
    const refineUiBusy = projectBusy(runtime);
    state.refine_enabled = refineOn;
    if (runtime.refineButton) {
        runtime.refineButton.disabled = refineUiBusy;
        runtime.refineButton.textContent = refineOn ? "REFINE: ON" : "REFINE: OFF";
        runtime.refineButton.title = refineOn
            ? "Direct latent upscale + refine is active; changing it invalidates generated clips"
            : "Enable direct latent upscale + H3 refine";
        runtime.refineButton.style.fontWeight = "700";
        runtime.refineButton.style.border = refineOn
            ? "1px solid rgba(191,166,255,.78)"
            : "1px solid rgba(255,255,255,.18)";
        runtime.refineButton.style.background = refineOn
            ? "rgba(112,78,190,.34)"
            : "rgba(255,255,255,.055)";
        runtime.refineButton.style.boxShadow = refineOn
            ? "0 0 0 1px rgba(145,110,230,.18) inset"
            : "none";
    }
    if (runtime.refinePanel) {
        runtime.refinePanel.style.display = refineOn ? "block" : "none";
        const shouldOpen = Boolean(runtime.refineSettingsOpen);
        if (runtime.refinePanel.open !== shouldOpen) runtime.refinePanel.open = shouldOpen;
    }
    if (runtime.refineScaleInput) {
        runtime.refineScaleInput.value = String(runtime.refineScaleWidget?.value ?? 1.5);
        runtime.refineScaleInput.disabled = refineUiBusy;
    }
    if (runtime.refineStepsInput) {
        runtime.refineStepsInput.value = String(runtime.refineStepsWidget?.value ?? 4);
        runtime.refineStepsInput.disabled = refineUiBusy;
    }
    if (runtime.refineDenoiseInput) {
        runtime.refineDenoiseInput.value = String(runtime.refineDenoiseWidget?.value ?? 0.30);
        runtime.refineDenoiseInput.disabled = refineUiBusy;
    }
    if (runtime.refineTargetLabel) {
        const target = currentRefineTargetResolution(node, runtime);
        runtime.refineTargetLabel.textContent = target
            ? `Final video: ${target.width} × ${target.height}`
            : "Final video: —";
    }
    const sourceVideo = activeContinueVideoDescriptor(runtime);
    if (runtime.generationModeWidget) runtime.generationModeWidget.value = fl2vaMode ? "fl2va" : "ref2va";
    if (runtime.motionContextWidget) runtime.motionContextWidget.value = state.motion_context !== false;
    if (runtime.refsSection) runtime.refsSection.style.display = "block";
    if (runtime.interruptButton) {
        const active = ["preparing", "sampling", "refining", "complete"].includes(String(runtime.activePhase || ""));
        const fullBatch = String(getWidget(node, "run_mode")?.value || "clip_by_clip") === "full_batch";
        runtime.interruptButton.style.display = active && fullBatch ? "inline-block" : "none";
        runtime.interruptButton.disabled = !active || !fullBatch || Boolean(runtime.interruptRequested || runtime.interruptRequestBusy);
        runtime.interruptButton.textContent = runtime.interruptRequested ? "Stopping…" : "Interrupt";
    }
    counter.textContent = fl2vaMode
        ? `${state.clips.length} plan${state.clips.length > 1 ? "s" : ""} • FL2VA`
        : sourceVideo
            ? `Clip 0 + ${state.clips.length} generated • ${refCount(runtime)} ref${refCount(runtime) === 1 ? "" : "s"}`
            : `${state.clips.length} clip${state.clips.length > 1 ? "s" : ""} • ${refCount(runtime)} ref${refCount(runtime) === 1 ? "" : "s"}${independentRef2va ? " • independent" : ""}`;
    status.textContent = runtime.statusText || "Ready";

    if (sourceVideo) renderContinueVideoCard(node, runtime);

    state.clips.forEach((clip, index) => {
        const card = document.createElement("div");
        card.className = "h3-extender-card";
        card.dataset.clipIndex = String(index);
        card.style.flex = `0 0 ${CARD_WIDTH}px`;
        card.style.width = `${CARD_WIDTH}px`;
        card.style.boxSizing = "border-box";
        card.style.padding = "9px";
        card.style.borderRadius = "8px";
        card.style.background = "rgba(20,20,20,.72)";
        card.style.border = "1px solid rgba(255,255,255,.13)";
        card.style.display = "flex";
        card.style.flexDirection = "column";
        card.style.minHeight = `${cardMinHeightForState(state)}px`;

        const st = cardStatus(node, runtime, clip, index);
        if (st === "rendering") {
            card.style.border = "3px solid rgba(70,210,255,1)";
            card.style.boxShadow = "0 0 0 1px rgba(70,210,255,.25), 0 0 16px rgba(70,210,255,.38)";
            card.style.background = "rgba(24,40,46,.88)";
        } else if (st === "validated") {
            card.style.borderColor = "rgba(80,210,120,.8)";
        } else if (st === "computed" || st === "candidate" || st === "current") {
            card.style.borderColor = "rgba(255,180,60,.9)";
        } else if (st === "cached") {
            card.style.borderColor = "rgba(90,155,230,.65)";
        }

        const head = document.createElement("div");
        head.style.display = "flex";
        head.style.alignItems = "center";
        head.style.gap = "7px";
        head.style.marginBottom = "5px";

        const title = document.createElement("strong");
        title.textContent = `CLIP ${index + 1}`;
        title.style.flex = "0 0 auto";
        title.style.whiteSpace = "nowrap";

        const name = document.createElement("input");
        name.type = "text";
        name.value = clip.name || "";
        name.placeholder = "name";
        name.title = "Optional clip/card name";
        name.style.flex = "1 1 0";
        name.style.minWidth = "0";
        name.style.height = "22px";
        name.style.boxSizing = "border-box";
        name.style.background = "rgba(0,0,0,.22)";
        name.style.border = "1px solid rgba(255,255,255,.12)";
        name.style.color = "inherit";
        name.style.borderRadius = "4px";
        name.style.padding = "2px 5px";
        name.style.fontSize = "11px";
        name.addEventListener("input", () => {
            if (name.value === clip.name) return;
            clip.name = name.value;
            updateHidden(node, runtime);
            // Keep focus while typing; no DOM rebuild here.
        });

        const colorWrap = document.createElement("div");
        colorWrap.style.display = "flex";
        colorWrap.style.alignItems = "center";
        colorWrap.style.gap = "2px";
        colorWrap.style.flex = "0 0 auto";

        const colorButton = document.createElement("button");
        colorButton.type = "button";
        colorButton.textContent = "🎨";
        const colorBusy = ["preparing", "sampling", "refining", "complete"].includes(String(runtime.activePhase || ""));
        const colorCached = randomAccess
            ? runtime.cachedClipIds?.has(String(clip.id))
            : index < Number(runtime.cachedCount || 0);
        colorButton.title = colorBusy
            ? "Color editing is disabled while the Extender is rendering"
            : colorCached
                ? "Edit color for this decoded clip"
                : "Color editor becomes available after this clip has been decoded";
        colorButton.disabled = colorBusy || !colorCached;
        colorButton.style.width = "27px";
        colorButton.style.height = "22px";
        colorButton.style.padding = "0";
        colorButton.style.borderRadius = "4px";
        colorButton.style.cursor = colorButton.disabled ? "default" : "pointer";
        colorButton.style.opacity = colorButton.disabled ? ".35" : ".9";
        colorButton.addEventListener("click", (event) => {
            event.preventDefault();
            event.stopPropagation();
            if (!colorButton.disabled) openClipColorEditor(node, runtime, index);
        });

        const colorCheck = document.createElement("span");
        colorCheck.textContent = colorAdjustmentIsNeutral(clip.color_adjustment) ? "" : "✓";
        colorCheck.title = colorCheck.textContent ? "Color correction applied" : "";
        colorCheck.style.width = "10px";
        colorCheck.style.fontSize = "11px";
        colorCheck.style.fontWeight = "700";
        colorCheck.style.color = "rgba(115,225,145,.95)";
        colorCheck.style.textAlign = "center";

        colorWrap.append(colorButton, colorCheck);

        const badge = document.createElement("span");
        badge.style.fontSize = "10px";
        badge.style.opacity = ".8";
        badge.textContent =
            st === "rendering"
                ? (
                    runtime.activePhase === "preparing"
                        ? "◆ PREPARING"
                        : runtime.activePhase === "complete"
                            ? "✓ COMPLETE"
                            : "▶ RENDERING"
                ) :
            st === "validated" ? "VALIDATED" :
            st === "computed" ? "● COMPUTED" :
            st === "candidate" ? "● CANDIDATE" :
            st === "current" ? "● NEXT" :
            st === "cached" ? "CACHE" : "○";

        head.append(title, name, colorWrap, badge);
        if (!fl2vaMode) {
            clip.local_refs = normalizeLocalRefs(clip.local_refs);
            const localCount = localRefCount(clip);
            const localConflicts = localRefsConflictSummary(node, runtime, clip);
            const refsButton = document.createElement("button");
            refsButton.type = "button";
            refsButton.textContent = `Refs ${localCount}`;
            refsButton.title = localConflicts.length
                ? `Local/global slot conflict: ${localConflicts.join(", ")}`
                : "Manage clip-local Picture / Video / Audio references";
            refsButton.style.height = "22px";
            refsButton.style.padding = "0 6px";
            refsButton.style.fontSize = "10px";
            refsButton.style.whiteSpace = "nowrap";
            if (localConflicts.length) {
                refsButton.style.borderColor = "rgba(255,115,70,.95)";
                refsButton.style.color = "#ffb39c";
            }
            refsButton.disabled = Boolean(runtime.refBusy || runtime.projectOperationBusy || projectBusy(runtime));
            refsButton.addEventListener("click", (event) => {
                event.preventDefault();
                event.stopPropagation();
                if (!refsButton.disabled) openLocalRefsPanel(node, runtime, index);
            });
            head.appendChild(refsButton);
        }
        if (randomAccess) {
            const insertButton = document.createElement("button");
            insertButton.type = "button";
            insertButton.textContent = "+";
            insertButton.title = fl2vaMode
                ? "Insert a new independent FL2VA plan after this one"
                : "Insert a new independent Ref2VA clip after this one";
            insertButton.style.width = "24px";
            insertButton.style.height = "22px";
            insertButton.style.padding = "0";
            insertButton.addEventListener("click", (e) => {
                e.preventDefault();
                state.clips.splice(index + 1, 0, newClip(index + 1));
                // Only FL2VA has an explicit Previous dependency. Independent
                // Ref2VA clips are stable-ID random-access and stay untouched.
                if (fl2vaMode && String(state.clips[index + 2]?.first_source || "manual") === "previous_clip") {
                    invalidateFl2vaPlanAndFollowers(runtime, index + 2, true);
                }
                updateHidden(node, runtime);
                render(node, runtime);
            });
            const deleteButton = document.createElement("button");
            deleteButton.type = "button";
            deleteButton.textContent = "×";
            deleteButton.title = fl2vaMode ? "Remove this FL2VA plan" : "Remove this independent Ref2VA clip";
            deleteButton.style.width = "24px";
            deleteButton.style.height = "22px";
            deleteButton.style.padding = "0";
            deleteButton.disabled = state.clips.length <= 1;
            deleteButton.addEventListener("click", (e) => {
                e.preventDefault();
                if (state.clips.length <= 1) return;
                state.clips.splice(index, 1);
                if (fl2vaMode) {
                    healFirstPlanPreviousSource(runtime);
                    if (String(state.clips[index]?.first_source || "manual") === "previous_clip") {
                        invalidateFl2vaPlanAndFollowers(runtime, index, true);
                    }
                }
                updateHidden(node, runtime);
                render(node, runtime);
            });
            head.append(insertButton, deleteButton);
        }
        card.appendChild(head);

        // FL2VA First/Last frames live in the shared media strip above the
        // cards. AddGuide anchors are dynamic and stay compact in a horizontal
        // per-card strip because every guide owns its own exact frame index.
        if (fl2vaMode) {
            clip.guides = normalizeGuideList(clip);
            const guideFrameCount = h3FrameCountForDuration(clip.duration);
            for (const guide of clip.guides) {
                guide.frame_idx = Math.max(
                    -guideFrameCount,
                    Math.min(guideFrameCount - 1, normalizeGuideFrameIdx(guide.frame_idx ?? 0)),
                );
            }

            const guideWrap = document.createElement("div");
            guideWrap.style.display = "flex";
            guideWrap.style.flexDirection = "column";
            guideWrap.style.gap = "4px";
            guideWrap.style.marginBottom = "7px";
            guideWrap.style.padding = "5px";
            guideWrap.style.border = "1px solid rgba(255,255,255,.11)";
            guideWrap.style.borderRadius = "6px";
            guideWrap.style.background = "rgba(0,0,0,.16)";

            const guideHeader = document.createElement("div");
            guideHeader.style.display = "flex";
            guideHeader.style.alignItems = "center";
            guideHeader.style.justifyContent = "space-between";
            guideHeader.style.gap = "6px";

            const guideTitle = document.createElement("div");
            guideTitle.textContent = `IMAGE GUIDES${clip.guides.length ? ` • ${clip.guides.length}` : ""}`;
            guideTitle.style.fontSize = "10px";
            guideTitle.style.fontWeight = "700";
            guideTitle.style.opacity = ".78";

            const guideAdd = document.createElement("button");
            guideAdd.type = "button";
            guideAdd.textContent = "+ Add Guide";
            guideAdd.title = "Add another MiniMax H3 image guide";
            guideAdd.style.height = "21px";
            guideAdd.style.fontSize = "9px";
            guideAdd.style.padding = "1px 7px";
            guideAdd.disabled = Boolean(
                runtime.refBusy
                || runtime.projectOperationBusy
                || projectBusy(runtime)
                || clip.guides.length >= MAX_FL2VA_GUIDES
            );
            guideAdd.addEventListener("click", (event) => {
                event.preventDefault();
                if (guideAdd.disabled) return;
                runtime.pendingFrameClip = index;
                runtime.pendingFrameKind = "guide";
                runtime.pendingFrameGuideIndex = clip.guides.length;
                runtime.frameFileInput?.click();
            });
            guideHeader.append(guideTitle, guideAdd);
            guideWrap.appendChild(guideHeader);

            const guideRow = document.createElement("div");
            guideRow.style.display = "flex";
            guideRow.style.gap = "6px";
            guideRow.style.alignItems = "flex-start";
            guideRow.style.overflowX = "auto";
            guideRow.style.overflowY = "hidden";
            guideRow.style.paddingBottom = clip.guides.length > 3 ? "3px" : "0";
            guideRow.style.minHeight = "82px";

            if (!clip.guides.length) {
                const emptyGuide = document.createElement("button");
                emptyGuide.type = "button";
                emptyGuide.textContent = "+";
                emptyGuide.title = "Load the first image guide";
                emptyGuide.style.flex = "0 0 72px";
                emptyGuide.style.width = "72px";
                emptyGuide.style.height = "76px";
                emptyGuide.style.fontSize = "24px";
                emptyGuide.style.opacity = ".55";
                emptyGuide.disabled = Boolean(runtime.refBusy || runtime.projectOperationBusy || projectBusy(runtime));
                emptyGuide.addEventListener("click", (event) => {
                    event.preventDefault();
                    if (emptyGuide.disabled) return;
                    runtime.pendingFrameClip = index;
                    runtime.pendingFrameKind = "guide";
                    runtime.pendingFrameGuideIndex = 0;
                    runtime.frameFileInput?.click();
                });
                guideRow.appendChild(emptyGuide);
            }

            clip.guides.forEach((guide, guideIndex) => {
                const guideRef = normalizeRefDescriptor(guide.frame);
                if (!guideRef) return;
                guide.frame = guideRef;

                const slot = document.createElement("div");
                slot.style.flex = "0 0 82px";
                slot.style.width = "82px";
                slot.style.minWidth = "82px";

                const guideThumb = document.createElement("div");
                guideThumb.style.width = "82px";
                guideThumb.style.height = "54px";
                guideThumb.style.position = "relative";
                guideThumb.style.display = "flex";
                guideThumb.style.alignItems = "center";
                guideThumb.style.justifyContent = "center";
                guideThumb.style.overflow = "hidden";
                guideThumb.style.border = "1px solid rgba(255,255,255,.15)";
                guideThumb.style.borderRadius = "5px";
                guideThumb.style.background = "rgba(0,0,0,.25)";
                guideThumb.title = `Guide ${guideIndex + 1} — double-click to edit`;

                const img = document.createElement("img");
                img.src = refImageUrl(guideRef);
                img.alt = `Clip ${index + 1} Guide ${guideIndex + 1}`;
                img.style.width = "100%";
                img.style.height = "100%";
                img.style.objectFit = "contain";
                img.draggable = false;
                img.addEventListener("dblclick", (event) => {
                    event.preventDefault();
                    event.stopPropagation();
                    openReferenceEditor(node, runtime, -1, guideRef, {
                        clipIndex: index,
                        kind: "guide",
                        guideIndex,
                    });
                });
                guideThumb.appendChild(img);

                const badge = document.createElement("div");
                badge.textContent = `G${guideIndex + 1}`;
                badge.style.position = "absolute";
                badge.style.left = "3px";
                badge.style.top = "3px";
                badge.style.padding = "1px 4px";
                badge.style.fontSize = "8px";
                badge.style.lineHeight = "12px";
                badge.style.borderRadius = "4px";
                badge.style.background = "rgba(0,0,0,.68)";
                badge.style.pointerEvents = "none";
                guideThumb.appendChild(badge);

                const clear = document.createElement("button");
                clear.type = "button";
                clear.textContent = "×";
                clear.title = `Remove Guide ${guideIndex + 1}`;
                clear.style.position = "absolute";
                clear.style.top = "3px";
                clear.style.right = "3px";
                clear.style.width = "19px";
                clear.style.height = "19px";
                clear.style.minWidth = "19px";
                clear.style.padding = "0";
                clear.style.borderRadius = "10px";
                clear.style.background = "rgba(0,0,0,.68)";
                clear.disabled = Boolean(runtime.refBusy || runtime.projectOperationBusy || projectBusy(runtime));
                clear.addEventListener("click", (event) => {
                    event.preventDefault();
                    event.stopPropagation();
                    if (!clear.disabled) removeClipFrame(node, runtime, index, "guide", guideIndex);
                });
                guideThumb.appendChild(clear);
                slot.appendChild(guideThumb);

                const guideControls = document.createElement("div");
                guideControls.style.display = "grid";
                guideControls.style.gridTemplateColumns = "53px 25px";
                guideControls.style.gap = "4px";
                guideControls.style.marginTop = "3px";

                const guideIdx = document.createElement("input");
                guideIdx.type = "number";
                guideIdx.min = String(-guideFrameCount);
                guideIdx.max = String(guideFrameCount - 1);
                guideIdx.step = "1";
                guideIdx.value = String(guide.frame_idx);
                guideIdx.title = `Guide ${guideIndex + 1} frame index. Valid range: ${-guideFrameCount} to ${guideFrameCount - 1}. Negative values count from the end.`;
                guideIdx.style.width = "53px";
                guideIdx.style.height = "22px";
                guideIdx.style.boxSizing = "border-box";
                guideIdx.style.fontSize = "9px";
                guideIdx.style.padding = "1px 3px";
                guideIdx.addEventListener("change", () => {
                    const next = Math.max(
                        -guideFrameCount,
                        Math.min(guideFrameCount - 1, normalizeGuideFrameIdx(guideIdx.value)),
                    );
                    guideIdx.value = String(next);
                    if (next !== guide.frame_idx) {
                        guide.frame_idx = next;
                        updateHidden(node, runtime);
                        captureNativeWorkflowState(node, runtime);
                        runtime.statusText = `Clip ${index + 1} Guide ${guideIndex + 1} → frame ${next}`;
                        render(node, runtime);
                    }
                });

                const replace = document.createElement("button");
                replace.type = "button";
                replace.textContent = "↻";
                replace.title = `Replace Guide ${guideIndex + 1}`;
                replace.style.width = "25px";
                replace.style.height = "22px";
                replace.style.padding = "0";
                replace.style.fontSize = "12px";
                replace.disabled = Boolean(runtime.refBusy || runtime.projectOperationBusy || projectBusy(runtime));
                replace.addEventListener("click", (event) => {
                    event.preventDefault();
                    if (replace.disabled) return;
                    runtime.pendingFrameClip = index;
                    runtime.pendingFrameKind = "guide";
                    runtime.pendingFrameGuideIndex = guideIndex;
                    runtime.frameFileInput?.click();
                });

                guideControls.append(guideIdx, replace);
                slot.appendChild(guideControls);
                guideRow.appendChild(slot);
            });

            guideWrap.appendChild(guideRow);
            card.appendChild(guideWrap);
        }

        card.appendChild(makeFieldLabel("Prompt"));
        const prompt = document.createElement("textarea");
        prompt.value = clip.prompt;
        prompt.spellcheck = false;
        prompt.dataset.h3PromptClipId = String(clip.id || `clip_${index + 1}`);
        // Nodes 2.0 uses the wheel over the canvas for graph zoom. Mark only
        // the prompt textarea as a wheel-capturing DOM control so scrolling
        // inside a long prompt stays inside the prompt instead of zooming the graph.
        prompt.dataset.captureWheel = "true";
        prompt.addEventListener("mouseenter", () => {
            const LG = globalThis.LiteGraph;
            const nodes2 = typeof LG?.vueNodesMode === "boolean"
                ? LG.vueNodesMode
                : Boolean(prompt.closest?.(".lg-node-widget"));
            if (!nodes2 || document.activeElement === prompt) return;
            try {
                prompt.focus({ preventScroll: true });
            } catch (_) {
                prompt.focus();
            }
        });
        prompt.style.width = "100%";
        // The prompt is the flexible section of the card. Keep a real minimum
        // but allow it to absorb extra height without pushing controls on top
        // of one another.
        const promptMinHeight = 170;
        prompt.style.height = `${promptMinHeight}px`;
        prompt.style.minHeight = `${promptMinHeight}px`;
        prompt.style.flex = `1 1 ${promptMinHeight}px`;
        prompt.style.resize = "vertical";
        prompt.style.boxSizing = "border-box";
        prompt.style.background = "rgba(0,0,0,.27)";
        prompt.style.border = "1px solid rgba(255,255,255,.15)";
        prompt.style.color = "inherit";
        prompt.style.borderRadius = "5px";
        prompt.style.padding = "6px";
        prompt.addEventListener("input", () => {
            if (prompt.value === clip.prompt) return;
            clip.prompt = prompt.value;
            updateHidden(node, runtime);
            // Do not rebuild the DOM while typing: that would steal focus.
        });
        // The input handler already synchronizes clip.prompt. Re-rendering the
        // whole node on blur destroyed/recreated this textarea and reset its
        // native scroll position every time the user clicked elsewhere.
        card.appendChild(prompt);

        clip.loras = normalizeClipLoras(clip.loras, clip.lora);
        // Remove the old single-LoRA property after migration so serialized
        // state has one authoritative representation from v14.79 onward.
        if (Object.prototype.hasOwnProperty.call(clip, "lora")) delete clip.lora;

        const loraGroup = document.createElement("div");
        loraGroup.style.display = "flex";
        loraGroup.style.flexDirection = "column";
        loraGroup.style.gap = "5px";
        loraGroup.style.marginTop = "6px";

        // Autogrow pattern: every selected LoRA gets its own row, followed by
        // exactly one empty selector. Choosing that empty selector appends a new
        // LoRA row; choosing (no LoRA) on an existing row removes it and compacts
        // the stack automatically.
        const loraRows = [...clip.loras, normalizeClipLora()];
        for (let loraIndex = 0; loraIndex < loraRows.length; loraIndex++) {
            const cfg = loraRows[loraIndex];
            const isAddRow = loraIndex >= clip.loras.length;
            const selectedLora = String(cfg.name || "");

            const loraRow = document.createElement("div");
            loraRow.style.display = "grid";
            loraRow.style.gridTemplateColumns = "minmax(0, 1fr) 70px";
            loraRow.style.gap = "6px";
            loraRow.style.alignItems = "end";

            const loraBox = document.createElement("div");
            loraBox.appendChild(makeFieldLabel(isAddRow ? "Add LoRA" : `LoRA ${loraIndex + 1}`));
            const loraSelect = document.createElement("select");
            loraSelect.style.width = "100%";
            loraSelect.style.minWidth = "0";
            loraSelect.style.boxSizing = "border-box";
            loraSelect.style.background = "rgba(0,0,0,.25)";
            loraSelect.style.border = "1px solid rgba(255,255,255,.15)";
            loraSelect.style.color = "inherit";
            loraSelect.style.borderRadius = "5px";
            loraSelect.style.padding = "4px 5px";
            loraSelect.title = runtime.loraListError
                ? `Could not refresh ComfyUI LoRAs: ${runtime.loraListError}`
                : "Optional model-only LoRA stack applied only to this clip. Selecting a LoRA automatically creates another empty selector.";

            const noneOption = document.createElement("option");
            noneOption.value = "";
            noneOption.textContent = runtime.loraListLoading
                ? "Loading LoRAs…"
                : (isAddRow ? "(no additional LoRA)" : "(remove LoRA)");
            loraSelect.appendChild(noneOption);

            const usedByOtherRows = new Set(
                clip.loras
                    .filter((_, index) => index !== loraIndex)
                    .map((entry) => String(entry?.name || ""))
                    .filter(Boolean)
            );
            const loraNames = Array.isArray(runtime.loraNames) ? [...runtime.loraNames] : [];
            if (selectedLora && !loraNames.includes(selectedLora)) {
                loraNames.unshift(selectedLora);
            }
            for (const loraName of loraNames) {
                if (usedByOtherRows.has(loraName) && loraName !== selectedLora) continue;
                const option = document.createElement("option");
                option.value = loraName;
                option.textContent = loraName === selectedLora && !runtime.loraNames?.includes?.(loraName)
                    ? `${loraName} (missing)`
                    : loraName;
                loraSelect.appendChild(option);
            }
            loraSelect.value = selectedLora;
            loraSelect.addEventListener("change", () => {
                const name = String(loraSelect.value || "").trim();
                if (isAddRow) {
                    if (name) clip.loras.push(normalizeClipLora({ name, strength: 1.0 }));
                } else if (!name) {
                    clip.loras.splice(loraIndex, 1);
                } else {
                    clip.loras[loraIndex] = normalizeClipLora({
                        ...clip.loras[loraIndex],
                        name,
                    });
                }
                updateHidden(node, runtime);
                captureNativeWorkflowState(node, runtime);
                render(node, runtime);
            });
            loraBox.appendChild(loraSelect);

            const loraStrengthBox = document.createElement("div");
            loraStrengthBox.appendChild(makeFieldLabel("Strength"));
            const loraStrength = makeNumberInput(cfg.strength, -100, 100, 0.01);
            loraStrength.title = "Per-clip LoRA strength applied to the H3 diffusion model.";
            loraStrength.disabled = isAddRow || !selectedLora;
            loraStrength.style.opacity = selectedLora && !isAddRow ? "1" : ".45";
            loraStrength.addEventListener("change", () => {
                if (isAddRow || !clip.loras[loraIndex]) return;
                clip.loras[loraIndex].strength = Math.max(-100, Math.min(100, Number(loraStrength.value || 0)));
                updateHidden(node, runtime);
                captureNativeWorkflowState(node, runtime);
            });
            loraStrengthBox.appendChild(loraStrength);

            loraRow.append(loraBox, loraStrengthBox);
            loraGroup.appendChild(loraRow);
        }
        card.appendChild(loraGroup);

        const row = document.createElement("div");
        row.style.display = "grid";
        row.style.gridTemplateColumns = "1fr 92px";
        row.style.gap = "7px";
        row.style.alignItems = "end";

        const seedBox = document.createElement("div");
        seedBox.appendChild(makeFieldLabel("Seed"));
        const seedRow = document.createElement("div");
        seedRow.style.display = "flex";
        seedRow.style.gap = "5px";
        const seed = makeNumberInput(clip.seed, 0, Number.MAX_SAFE_INTEGER, 1);
        seed.style.minWidth = "0";
        seed.addEventListener("change", () => {
            const v = Math.max(0, Math.min(Number.MAX_SAFE_INTEGER, Math.trunc(Number(seed.value || 0))));
            if (v !== clip.seed) {
                clip.seed = v;
                updateHidden(node, runtime);
                render(node, runtime);
            }
        });
        const dice = document.createElement("button");
        dice.textContent = "🎲";
        dice.title = "Randomize seed";
        dice.style.width = "32px";
        dice.addEventListener("click", (e) => {
            e.preventDefault();
            clip.seed = randomSeed();
            updateHidden(node, runtime);
            render(node, runtime);
        });
        seedRow.append(seed, dice);
        seedBox.appendChild(seedRow);

        const seedMode = document.createElement("select");
        seedMode.title = "Seed behavior after a generated candidate";
        seedMode.style.width = "100%";
        seedMode.style.marginTop = "4px";
        seedMode.style.boxSizing = "border-box";
        seedMode.style.background = "rgba(0,0,0,.25)";
        seedMode.style.border = "1px solid rgba(255,255,255,.15)";
        seedMode.style.color = "inherit";
        seedMode.style.borderRadius = "5px";
        seedMode.style.padding = "4px 5px";
        for (const [value, label] of [
            ["randomize", "after: randomize"],
            ["fixed", "after: fixed"],
            ["increment", "after: increment"],
            ["decrement", "after: decrement"],
        ]) {
            const option = document.createElement("option");
            option.value = value;
            option.textContent = label;
            seedMode.appendChild(option);
        }
        seedMode.value = clip.seed_mode || "randomize";
        seedMode.addEventListener("change", () => {
            clip.seed_mode = seedMode.value;
            updateHidden(node, runtime);
        });
        seedBox.appendChild(seedMode);

        const durBox = document.createElement("div");
        durBox.appendChild(makeFieldLabel("Duration s"));
        const duration = makeNumberInput(clip.duration, 0.25, 150, 0.1);
        duration.addEventListener("change", () => {
            const v = Math.max(0.25, Math.min(150, Number(duration.value || 10)));
            if (Math.abs(v - clip.duration) > 1e-9) {
                clip.duration = v;
                const frameCount = h3FrameCountForDuration(v);
                clip.guides = normalizeGuideList(clip);
                for (const guide of clip.guides) {
                    const guideIdx = normalizeGuideFrameIdx(guide.frame_idx ?? 0);
                    guide.frame_idx = Math.max(-frameCount, Math.min(frameCount - 1, guideIdx));
                }
                updateHidden(node, runtime);
                render(node, runtime);
            }
        });
        durBox.appendChild(duration);
        row.append(seedBox, durBox);
        card.appendChild(row);

        const foot = document.createElement("div");
        foot.style.display = "flex";
        foot.style.alignItems = "center";
        foot.style.justifyContent = "space-between";
        foot.style.marginTop = "9px";

        const validateLabel = document.createElement("label");
        validateLabel.style.display = "flex";
        validateLabel.style.alignItems = "center";
        validateLabel.style.gap = "6px";
        validateLabel.style.cursor = "pointer";
        const validated = document.createElement("input");
        validated.type = "checkbox";
        validated.checked = clip.validated;
        validated.addEventListener("change", async () => {
            const wasValidated = Boolean(clip.validated);
            let persistValidation = false;
            const fl2vaValidationSnapshot = fl2vaMode ? {
                validated: (state.clips || []).map((item) => Boolean(item?.validated)),
                validatedClipIds: new Set(runtime.validatedClipIds || []),
                computedClipIds: new Set(runtime.computedClipIds || []),
                computedIndices: new Set(runtime.computedIndices || []),
            } : null;

            if (randomAccess) {
                // Random-access plans/clips validate independently, but a clip
                // can only be marked Validated when its physical cache exists.
                if (validated.checked) {
                    const cached = runtime.cachedClipIds?.has(String(clip.id));
                    if (!cached) {
                        clip.validated = false;
                        validated.checked = false;
                        runtime.statusText = `Clip ${index + 1} cannot be marked Validated because its cache does not exist yet.`;
                    } else {
                        clip.validated = true;
                    }
                } else {
                    clip.validated = false;
                }
                if (Boolean(clip.validated) !== wasValidated) {
                    if (independentRef2va) {
                        persistValidation = true;
                    } else if (fl2vaMode) {
                        persistValidation = true;
                        if (!Boolean(clip.validated)) {
                            const affected = [index, ...fl2vaPreviousDependentIndices(state, index)];
                            for (const affectedIndex of affected) {
                                const affectedClip = state.clips?.[affectedIndex];
                                if (!affectedClip) continue;
                                affectedClip.validated = false;
                                const affectedId = String(affectedClip.id || "");
                                if (affectedId) {
                                    runtime.validatedClipIds?.delete(affectedId);
                                    runtime.computedClipIds?.delete(affectedId);
                                }
                                runtime.computedIndices?.delete(affectedIndex);
                            }
                            runtime.validatedCount = runtime.validatedClipIds?.size || 0;
                        }
                    }
                }
            } else {
                if (validated.checked) {
                    // Ref2VA Motion ON is sequential, but the UI may already
                    // contain cards that have never been rendered. Match the
                    // random-access modes here: a card without a physical cache
                    // cannot be committed as Validated. This also prevents an
                    // unnecessary out-of-range manifest request.
                    if (!clipHasPhysicalCache(runtime, clip, index)) {
                        clip.validated = false;
                        validated.checked = false;
                        runtime.statusText = `Clip ${index + 1} cannot be marked Validated because its cache does not exist yet.`;
                    } else {
                        clip.validated = true;
                    }
                } else {
                    invalidateFrom(state, index);
                }
                let open = false;
                for (const c of state.clips) {
                    if (open) c.validated = false;
                    else if (!c.validated) open = true;
                }
                // Ref2VA Motion ON is causal, but its disk manifest is still
                // authoritative after a browser refresh. Persist the exact
                // manual prefix change just like the random-access modes persist
                // their explicit per-clip validation state.
                if (String(state?.generation_mode || "ref2va") === "ref2va"
                    && state?.motion_context !== false
                    && Boolean(clip.validated) !== wasValidated) {
                    persistValidation = true;
                }
            }
            updateHidden(node, runtime);
            // Nodes 2.0 captures native control edits around pointer events.
            // Validation is a custom DOM checkbox that mutates clips_json after
            // that capture point, so commit the new hidden-widget value now.
            // Otherwise immediately changing run_mode can resurrect the previous
            // validation snapshot and send a validated clip back to the sampler.
            captureNativeWorkflowState(node, runtime);

            // Validation is restored from the disk manifest after F5 in all
            // three generation modes. Persist both manual directions so the
            // authoritative manifest and the card checkbox always agree. In
            // FL2VA, explicit Previous followers are invalidated together with
            // their changed predecessor, while the first manual follower stops
            // propagation.
            if (persistValidation) {
                const requestedValidated = Boolean(clip.validated);
                validated.disabled = true;
                const persisted = await persistLocalRefInvalidation(
                    node, runtime, index, requestedValidated
                );
                validated.disabled = false;
                if (!persisted) {
                    if (fl2vaMode && fl2vaValidationSnapshot) {
                        for (let i = 0; i < (state.clips || []).length; i++) {
                            if (i < fl2vaValidationSnapshot.validated.length) {
                                state.clips[i].validated = Boolean(fl2vaValidationSnapshot.validated[i]);
                            }
                        }
                        runtime.validatedClipIds = new Set(fl2vaValidationSnapshot.validatedClipIds);
                        runtime.computedClipIds = new Set(fl2vaValidationSnapshot.computedClipIds);
                        runtime.computedIndices = new Set(fl2vaValidationSnapshot.computedIndices);
                        runtime.validatedCount = runtime.validatedClipIds.size;
                        validated.checked = Boolean(state.clips?.[index]?.validated);
                    } else {
                        clip.validated = wasValidated;
                        validated.checked = wasValidated;
                        if (independentRef2va) {
                            if (wasValidated) runtime.validatedClipIds?.add(String(clip.id));
                            else runtime.validatedClipIds?.delete(String(clip.id));
                            runtime.validatedCount = runtime.validatedClipIds?.size || 0;
                        } else {
                            runtime.validatedCount = validatedPrefixFromState(state);
                            runtime.validatedClipIds = new Set(
                                (state.clips || [])
                                    .slice(0, runtime.validatedCount)
                                    .map((item) => String(item?.id || ""))
                                    .filter(Boolean)
                            );
                        }
                    }
                    updateHidden(node, runtime);
                    captureNativeWorkflowState(node, runtime);
                    render(node, runtime);
                    return;
                }
                if (independentRef2va) {
                    if (requestedValidated) runtime.validatedClipIds?.add(String(clip.id));
                    else runtime.validatedClipIds?.delete(String(clip.id));
                    runtime.validatedCount = runtime.validatedClipIds?.size || 0;
                } else if (fl2vaMode) {
                    if (requestedValidated) {
                        runtime.validatedClipIds?.add(String(clip.id));
                        runtime.computedClipIds?.delete(String(clip.id));
                        runtime.computedIndices?.delete(index);
                    } else {
                        const affected = [index, ...fl2vaPreviousDependentIndices(state, index)];
                        for (const affectedIndex of affected) {
                            const affectedClip = state.clips?.[affectedIndex];
                            const affectedId = String(affectedClip?.id || "");
                            if (affectedId) {
                                runtime.validatedClipIds?.delete(affectedId);
                                runtime.computedClipIds?.delete(affectedId);
                            }
                            runtime.computedIndices?.delete(affectedIndex);
                        }
                    }
                    runtime.validatedCount = runtime.validatedClipIds?.size || 0;
                } else {
                    runtime.validatedCount = validatedPrefixFromState(state);
                    runtime.validatedClipIds = new Set(
                        (state.clips || [])
                            .slice(0, runtime.validatedCount)
                            .map((item) => String(item?.id || ""))
                            .filter(Boolean)
                    );
                    // Keep the interrupted Full-Batch checkpoint labels causal:
                    // validating a candidate consumes its own COMPUTED marker;
                    // invalidating clip N revokes COMPUTED for N and every later
                    // clip because they depend on that Motion Context chain.
                    if (requestedValidated) {
                        runtime.computedIndices?.delete(index);
                    } else {
                        runtime.computedIndices = new Set(
                            [...(runtime.computedIndices || [])]
                                .filter((value) => Number(value) < index)
                        );
                    }
                }
                snapshotModeValidation(runtime);
            }

            render(node, runtime);
        });
        validateLabel.append(validated, document.createTextNode("Validated"));

        const infoWrap = document.createElement("div");
        infoWrap.style.display = "flex";
        infoWrap.style.alignItems = "center";
        infoWrap.style.gap = "6px";

        if (st === "computed") {
            const reroll = document.createElement("button");
            reroll.type = "button";
            reroll.textContent = "↻";
            reroll.title = fl2vaMode
                ? "Discard this computed checkpoint so this FL2VA plan is rendered again"
                : (independentRef2va
                    ? "Discard this computed checkpoint so only this independent Ref2VA clip is rendered again"
                    : "Discard this computed checkpoint; Ref2VA will rerender this clip and the following chain");
            reroll.style.width = "27px";
            reroll.style.height = "22px";
            reroll.style.padding = "0";
            reroll.disabled = Boolean(runtime.discardComputedBusy || ["preparing", "sampling", "refining", "complete"].includes(String(runtime.activePhase || "")));
            reroll.addEventListener("click", (event) => {
                event.preventDefault();
                event.stopPropagation();
                if (!reroll.disabled) discardComputedClip(node, runtime, index);
            });
            infoWrap.appendChild(reroll);
        }

        const info = document.createElement("span");
        const aligned = h3FrameCountForDuration(clip.duration);
        info.textContent = `${aligned}f / ${(aligned / 24).toFixed(3)}s`;
        info.style.fontSize = "10px";
        info.style.opacity = ".65";
        infoWrap.appendChild(info);

        foot.append(validateLabel, infoWrap);
        card.appendChild(foot);
        cards.appendChild(card);
        restorePromptUiState(prompt, runtime, clip.id);
    });

    // Every card is attached: put the strips back where they were. FL2VA
    // First/Last frames follow the clip strip; the reference strip restored
    // its own position in renderReferences().
    restoreStripScroll(cards, cardsScroll);
    if (runtime.refsRow) {
        if (fl2vaMode) {
            restoreStripScroll(runtime.refsRow, { left: Number(cards.scrollLeft) || 0, top: 0 });
        } else if (resetStripScroll) {
            restoreStripScroll(runtime.refsRow, { left: 0, top: 0 });
        }
    }
    resumeCardNavigation(runtime);

    // Nodes 2.0 can recompute the DOM-widget grid after the Extender rebuilds
    // its cards (for example when toggling a Validated checkbox). During that
    // Vue layout pass the timeline may temporarily fall back to intrinsic card
    // height, leaving unused space below until a manual node resize occurs.
    // Reapply the same Nodes 2.0 grid/elastic-height normalization after Vue
    // has committed the rebuilt DOM. Legacy never enters this branch.
    if (globalThis.LiteGraph?.vueNodesMode === true) {
        requestAnimationFrame(() => {
            requestAnimationFrame(() => syncDomHeight(node, runtime, false));
        });
    }
}

function nodes2NormalizeWidgetGrid(runtime) {
    const root = runtime?.root;
    if (!root?.isConnected) return null;
    const timelineRow = root.closest?.(".lg-node-widget");
    const grid = timelineRow?.parentElement?.closest?.(".lg-node-widgets")
        || timelineRow?.parentElement;
    if (!timelineRow || !grid?.classList?.contains("lg-node-widgets")) return null;

    // Vue Nodes 2.0 generates an explicit grid-template-rows list from its
    // processed widget model. Our serialized multiline clips_json widget is
    // intentionally hidden with CSS, but Vue can still keep its original
    // expanding `auto` track in that list. On a manual vertical resize that
    // invisible track absorbs free height and pushes resolution_mode away from
    // its control while starving the Extender DOM row. Rebuild the track list
    // from the rows that are ACTUALLY visible in the DOM: native controls stay
    // min-content and only the Extender timeline owns the remaining 1fr.
    const visibleRows = Array.from(grid.children).filter((row) => {
        if (!(row instanceof HTMLElement)) return false;
        if (!row.classList.contains("col-span-full")) return false;
        return getComputedStyle(row).display !== "none";
    });
    if (!visibleRows.includes(timelineRow)) return null;

    const minH = nodes2MinHeightForState(runtime.state);
    const tracks = visibleRows.map((row) =>
        row === timelineRow ? `minmax(${minH}px, 1fr)` : "min-content"
    );
    const template = tracks.join(" ");
    if (grid.style.gridTemplateRows !== template) {
        grid.style.gridTemplateRows = template;
    }
    grid.style.flex = "1 1 auto";
    runtime.nodes2WidgetGrid = grid;
    ensureNodes2WidgetGridObserver(runtime, grid);
    return timelineRow;
}

function ensureNodes2WidgetGridObserver(runtime, grid) {
    if (!runtime || !grid || globalThis.LiteGraph?.vueNodesMode !== true) return;
    if (runtime.nodes2WidgetGridObserver && runtime.nodes2ObservedWidgetGrid === grid) return;

    runtime.nodes2WidgetGridObserver?.disconnect?.();
    runtime.nodes2ObservedWidgetGrid = grid;
    runtime.nodes2WidgetGridObserver = new MutationObserver(() => {
        if (globalThis.LiteGraph?.vueNodesMode !== true) return;
        if (!runtime?.root?.isConnected || !grid?.isConnected) return;
        // Vue rewrites WidgetGrid inline sizing during node resize, execution
        // state changes and widget refreshes. Re-normalize in this mutation
        // microtask, before the browser paints an intermediate collapsed row.
        const row = nodes2NormalizeWidgetGrid(runtime);
        applyNodes2TimelineHeight(runtime, row);
    });
    runtime.nodes2WidgetGridObserver.observe(grid, {
        attributes: true,
        attributeFilter: ["style"],
        childList: true,
    });
}

function applyNodes2TimelineHeight(runtime, timelineRow = null) {
    const root = runtime?.root;
    const cards = runtime?.cards;
    if (!root || !cards) return;
    const minH = nodes2MinHeightForState(runtime.state);

    // Nodes 2.0 owns the grid-track height. Never copy the current pixel height
    // back onto the DOM root: after an upward resize that pixel value becomes
    // intrinsic content and the Vue grid can no longer shrink the node again.
    // Instead the row keeps a stable minimum and the Extender simply fills 100%
    // of whatever height Vue currently allocates, in either direction.
    if (timelineRow) {
        timelineRow.style.minHeight = `${minH}px`;
        timelineRow.style.height = "auto";
        timelineRow.style.overflow = "hidden";
    }
    root.style.height = "100%";
    root.style.minHeight = `${minH}px`;
    root.style.maxHeight = "none";
    root.style.flex = "1 1 0";
    root.style.overflow = "hidden";
    cards.style.height = "auto";
    cards.style.flex = "1 1 0";
    cards.style.minHeight = `${cardMinHeightForState(runtime.state) + CARD_SCROLLBAR_SPACE}px`;
}

function ensureNodes2TimelineObserver(node, runtime, timelineRow) {
    // No observer is needed anymore. The Nodes 2.0 grid track is the source of
    // truth and root/cards fill it with percentage/flex sizing. Keeping a
    // ResizeObserver that writes measured pixels back into the content would
    // recreate the one-way growth latch we are explicitly avoiding.
    runtime.nodes2TimelineObserver?.disconnect?.();
    runtime.nodes2TimelineObserver = null;
    runtime.nodes2ObservedTimelineRow = timelineRow || null;
}

function syncDomHeight(node, runtime, forceMin = false, retry = 0) {
    if (!node || !runtime?.domWidget || runtime.syncingDomHeight) return;

    const mode = domWidgetRenderMode(runtime.root);
    if (mode === "pending") {
        if (retry < 12) {
            requestAnimationFrame(() => syncDomHeight(node, runtime, forceMin, retry + 1));
        }
        return;
    }

    // Nodes 2.0 owns the DOM-widget row height. Never derive a new getHeight
    // value from node.size here: node.size -> DOM getHeight -> node.size is the
    // feedback loop that created the infinite-height nodes.
    if (mode === "nodes2") {
        setLegacyExtenderWidgetFullWidth(runtime, false);
        const currentH = Number(node.size?.[1] || 0);
        const y = Number(runtime.domWidget.last_y);
        const nodes2MinH = nodes2MinHeightForState(runtime.state);
        const fallbackH = Number.isFinite(y) && y > 0
            ? y + nodes2MinH + BOTTOM_PAD
            : nodes2MinH + 180;

        // One-time recovery for workflows that were already saved with a
        // runaway height by an older build. This is not DOM-driven resizing;
        // it only removes a clearly corrupted value.
        if (
            runtime.lastRenderMode !== "nodes2" &&
            obviouslyPoisonedHeight(currentH, fallbackH)
        ) {
            runtime.syncingDomHeight = true;
            try {
                const rememberedLegacyH = Number(runtime.legacyNodeHeight);
                const targetH = (
                    Number.isFinite(rememberedLegacyH) &&
                    !obviouslyPoisonedHeight(rememberedLegacyH, fallbackH)
                )
                    ? Math.max(fallbackH, rememberedLegacyH)
                    : fallbackH;
                const targetW = Math.max(
                    NODE_MIN_WIDTH,
                    Number(node.size?.[0] || NODE_MIN_WIDTH)
                );
                node.setSize([targetW, targetH]);
            } finally {
                runtime.syncingDomHeight = false;
            }
        }

        runtime.lastRenderMode = "nodes2";

        // Vue owns the node height, but the Extender owns which of its widget
        // rows is allowed to expand. Normalize the Nodes 2.0 grid so hidden
        // serialized multiline widgets cannot keep an invisible `auto` track.
        const timelineRow = nodes2NormalizeWidgetGrid(runtime);
        ensureNodes2TimelineObserver(node, runtime, timelineRow);
        applyNodes2TimelineHeight(runtime, timelineRow);
        runtime.root.style.setProperty("--comfy-widget-min-height", `${nodes2MinH}px`);
        runtime.root.style.paddingTop = `${5 + NODES2_TOP_GAP}px`;
        return;
    }

    // Legacy only: prevent ComfyUI from pinning the DOM widget to the stale
    // sidebar-adjusted host width. Keep widget.width undefined so LiteGraph
    // always falls back to the live node width, exactly like Final Decode.
    setLegacyExtenderWidgetFullWidth(runtime, true);

    const y = Number(runtime.domWidget.last_y);
    if (!Number.isFinite(y) || y <= 0) {
        if (retry < 12) {
            requestAnimationFrame(() => syncDomHeight(node, runtime, forceMin, retry + 1));
        }
        return;
    }

    // Remove Nodes 2.0-only intrinsic sizing when returning to Legacy.
    runtime.nodes2TimelineObserver?.disconnect?.();
    runtime.nodes2TimelineObserver = null;
    runtime.nodes2ObservedTimelineRow = null;
    runtime.nodes2WidgetGridObserver?.disconnect?.();
    runtime.nodes2WidgetGridObserver = null;
    runtime.nodes2ObservedWidgetGrid = null;
    runtime.nodes2WidgetGrid = null;
    runtime.root.style.paddingTop = "5px";
    runtime.root.style.minHeight = "0";
    runtime.root.style.setProperty("--comfy-widget-min-height", `${UI_MIN_HEIGHT}px`);
    runtime.root.style.maxHeight = "none";
    runtime.root.style.flex = "0 0 auto";
    runtime.root.style.overflow = "hidden";

    runtime.syncingDomHeight = true;
    try {
        let w = Math.max(NODE_MIN_WIDTH, Number(node.size?.[0] || NODE_MIN_WIDTH));
        let h = Number(node.size?.[1] || 0);
        const uiMinH = uiMinHeightForState(runtime.state);
        const minNodeH = y + uiMinH + BOTTOM_PAD;
        const returningFromNodes2 = runtime.lastRenderMode === "nodes2";

        if (returningFromNodes2) {
            // Restore the last real Legacy height. If this node was first opened
            // in Nodes 2.0 (so there is no stored Legacy size), start from the
            // calculated Legacy minimum instead of inheriting a Vue runaway.
            const rememberedLegacyH = Number(runtime.legacyNodeHeight);
            h = (
                Number.isFinite(rememberedLegacyH) &&
                !obviouslyPoisonedHeight(rememberedLegacyH, minNodeH)
            )
                ? Math.max(minNodeH, rememberedLegacyH)
                : minNodeH;
        } else if (
            runtime.lastRenderMode == null &&
            obviouslyPoisonedHeight(h, minNodeH)
        ) {
            // Also heal workflows that are opened directly in Legacy after an
            // older version serialized an absurd height.
            h = minNodeH;
        } else if (forceMin && h < minNodeH) {
            h = minNodeH;
        }

        if (w !== Number(node.size?.[0]) || h !== Number(node.size?.[1])) {
            node.setSize([w, h]);
        }

        const actualH = Number(node.size?.[1] || h);
        const available = Math.max(uiMinH, actualH - y - BOTTOM_PAD);
        runtime.root.style.height = `${available}px`;
        runtime.cards.style.height = `${Math.max(340, available - 55 - (runtime.state?.refine_enabled ? 66 : 0) - REF_SECTION_HEIGHT)}px`;
        runtime.cards.style.flex = "0 0 auto";
        runtime.cards.style.minHeight = "";
        runtime.domHeight = available;
        if (!obviouslyPoisonedHeight(actualH, minNodeH)) {
            runtime.legacyNodeHeight = actualH;
        }
        runtime.lastRenderMode = "legacy";
        node.graph?.setDirtyCanvas(true, true);
    } finally {
        runtime.syncingDomHeight = false;
    }
}

function installInvalidationHooks(node, runtime) {
    // Image references are no longer graph sockets. Other input/parameter
    // changes deliberately preserve explicit clip validation as before.
}


function hydrateRuntimeFromNativeWidgets(node, runtime, restoreCache = false) {
    if (!node || !runtime) return;

    // Native workflow widgets are the only persistence source. No onSerialize
    // interception, no node-property mirror, no widgets_values rewriting.
    const rawState = String(runtime.jsonWidget?.value || "");
    const state = parseState(rawState);
    const mode = persistentGenerationMode(node, rawState);
    const motionContext = persistentMotionContext(node, rawState);
    state.motion_context = motionContext;
    activateModeState(state, mode);
    runtime.state = state;
    if (runtime.generationModeWidget) runtime.generationModeWidget.value = mode;
    if (runtime.motionContextWidget) runtime.motionContextWidget.value = motionContext;

    runtime.refsState = parseRefsState(runtime.refsWidget?.value);
    // node.properties is restored by ComfyUI during node.configure(). buildUi()
    // can run before that restore, so always re-read the persisted Refine panel
    // state during hydration instead of keeping the construction-time default.
    runtime.refineSettingsOpen = refineSettingsOpenFromNode(node);
    snapshotModeValidation(runtime, mode, motionContext);
    const restoredValidatedPrefix = validatedPrefixFromState(runtime.state);
    runtime.cachedCount = restoredValidatedPrefix;
    runtime.validatedCount = restoredValidatedPrefix;

    const removedLegacyRefs = removeLegacyImageRefInputs(node);
    syncDynamicAVReferenceInputs(node, runtime);
    if (removedLegacyRefs && refCount(runtime) === 0) {
        runtime.statusText = "Legacy image-ref sockets removed — load references in the Extender";
    }

    const resolutionMode = String(getWidget(node, "resolution_mode")?.value || "manual");
    const savedManualResolution = normalizedManualResolution(runtime.state?.manual_resolution);
    if (resolutionMode === "manual") {
        rememberManualResolution(
            node,
            runtime,
            Number(getWidget(node, "width")?.value || runtime.manualWidth || 896),
            Number(getWidget(node, "height")?.value || runtime.manualHeight || 576),
        );
    } else if (savedManualResolution) {
        // Auto mirrors width/height, so the widgets are not a reliable place to
        // recover the independent Manual fallback after a frontend rebuild.
        rememberManualResolution(
            node,
            runtime,
            savedManualResolution.width,
            savedManualResolution.height,
        );
    } else if (!hasAutoResolutionGuide(runtime)) {
        // Migration for workflows saved before v2.8.2: with Auto and no usable
        // reference, the live width/height values are the actual fallback.
        rememberManualResolution(
            node,
            runtime,
            Number(getWidget(node, "width")?.value || runtime.manualWidth || 896),
            Number(getWidget(node, "height")?.value || runtime.manualHeight || 576),
        );
        runtime.jsonWidget.value = serializeState(runtime.state);
    }

    render(node, runtime);
    syncResolutionMirror(node, runtime);
    syncDomHeight(node, runtime, true);
    if (restoreCache) restoreCacheState(node, runtime);
}

function finalizeRuntimeAfterGraphLoad(node, runtime) {
    if (!node || !runtime) return;
    runtime.hydrating = false;
    runtime.ready = true;
    hydrateRuntimeFromNativeWidgets(node, runtime, true);
    // A VIDEO connection is graph state rather than a native widget value.
    // Probe it only after ComfyUI has finished restoring links so F5/tab loads
    // never race the existing hydration/socket-order protection.
    setTimeout(() => { void refreshContinueVideoSocketState(node, runtime); }, 0);
}

function buildUi(node) {
    if (node.__h3Extender) return node.__h3Extender;

    const jsonWidget = getWidget(node, "clips_json");
    const refsWidget = getWidget(node, "refs_json");
    const generationModeWidget = getWidget(node, "generation_mode");
    const motionContextWidget = getWidget(node, "motion_context");
    const refineEnabledWidget = getWidget(node, "refine_enabled") || { name: "refine_enabled", value: false };
    const refineScaleWidget = getWidget(node, "refine_scale") || { name: "refine_scale", value: 1.5 };
    const refineStepsWidget = getWidget(node, "refine_steps") || { name: "refine_steps", value: 4 };
    const refineDenoiseWidget = getWidget(node, "refine_denoise") || { name: "refine_denoise", value: 0.30 };
    const contextLengthWidget = getWidget(node, "context_length");
    const audioContextLengthWidget = getWidget(node, "audio_context_length");
    if (!jsonWidget || !refsWidget || !generationModeWidget || !motionContextWidget) return null;
    hideNativeWidget(node, jsonWidget);
    hideNativeWidget(node, refsWidget);
    hideNativeWidget(node, generationModeWidget);
    hideNativeWidget(node, motionContextWidget);
    if (getWidget(node, "refine_enabled")) hideNativeWidget(node, refineEnabledWidget);
    if (getWidget(node, "refine_scale")) hideNativeWidget(node, refineScaleWidget);
    if (getWidget(node, "refine_steps")) hideNativeWidget(node, refineStepsWidget);
    if (getWidget(node, "refine_denoise")) hideNativeWidget(node, refineDenoiseWidget);

    const state = parseState(jsonWidget.value);
    state.refine_enabled = boolValue(refineEnabledWidget.value, false);
    // Initial node construction can happen before a saved workflow has been
    // configured. This state is display-only until loadedGraphNode hydrates it
    // from the native serialized widgets.
    const persistedMode = persistentGenerationMode(node, jsonWidget.value);
    generationModeWidget.value = persistedMode;
    const persistedMotion = persistentMotionContext(node, jsonWidget.value);
    motionContextWidget.value = persistedMotion;
    state.motion_context = persistedMotion;
    activateModeState(state, persistedMode);
    const refsState = parseRefsState(refsWidget.value);

    const root = document.createElement("div");
    root.dataset.h3ExtenderRoot = "1";
    root.style.width = "100%";
    root.style.minWidth = "0";
    const initialUiMinHeight = uiMinHeightForState(state);
    root.style.height = `${initialUiMinHeight}px`;
    root.style.minHeight = `${initialUiMinHeight}px`;
    // Official DOMWidgetImpl.computeLayoutSize() reads this CSS variable as a
    // fallback to getMinHeight. Keeping both makes the intrinsic contract clear
    // to current and slightly older Nodes 2.0 frontends.
    root.style.setProperty("--comfy-widget-min-height", `${nodes2MinHeightForState(state)}px`);
    root.style.boxSizing = "border-box";
    root.style.display = "flex";
    root.style.flexDirection = "column";
    root.style.padding = "5px 0 0";
    root.style.overflow = "hidden";

    const toolbar = document.createElement("div");
    toolbar.style.display = "flex";
    toolbar.style.minWidth = "0";
    toolbar.style.gap = "7px";
    toolbar.style.alignItems = "center";
    toolbar.style.marginBottom = "7px";

    const modeButton = document.createElement("button");
    modeButton.title = "Switch between Ref2VA + Motion Context and independent FL2VA plans";
    modeButton.addEventListener("click", async (e) => {
        e.preventDefault();
        if (projectBusy(runtime)) return;
        const current = runtime.state.generation_mode === "fl2va" ? "fl2va" : "ref2va";
        const next = current === "fl2va" ? "ref2va" : "fl2va";
        const sourceActive = Boolean(runtime.continueVideoSocketConnected || activeContinueVideoDescriptor(runtime));

        if (sourceActive) {
            try {
                await invalidateContinueVideoModeCaches(
                    node,
                    runtime,
                    next,
                    runtime.state?.motion_context !== false,
                );
            } catch (error) {
                runtime.statusText = "Clip 0 mode switch failed";
                render(node, runtime);
                alert(String(error?.message || error));
                return;
            }
            // Clip 0 is kept, but every generated clip/cache in every mode is
            // invalid after changing generation semantics.
            invalidateAllGeneratedStateForContinueModeSwitch(runtime);
            activateModeState(runtime.state, next);
            for (const clip of runtime.state.clips || []) clip.validated = false;
        } else {
            // Historical behavior without Clip 0: REF2VA and FL2VA own separate
            // timelines and can restore their independent validation/cache state.
            snapshotModeValidation(runtime);
            activateModeState(runtime.state, next);
            if (!restoreModeValidation(runtime)) {
                for (const clip of runtime.state.clips) clip.validated = false;
            }
            runtime.cachedClipIds = new Set();
            runtime.validatedClipIds = new Set();
            runtime.computedIndices = new Set();
            runtime.computedClipIds = new Set();
            runtime.checkpointActive = false;
            runtime.checkpointInterrupted = false;
            runtime.checkpointSnapshotCount = 0;
            runtime.cachedCount = 0;
            runtime.validatedCount = 0;
            runtime.cacheStateRestored = false;
        }

        generationModeWidget.value = next;
        runtime.statusText = sourceActive
            ? "Clip 0 kept • mode changed • all generated clips invalidated"
            : runtime.statusText;
        updateHidden(node, runtime);
        captureNativeWorkflowState(node, runtime);
        // REF2VA and FL2VA show separate timelines: open the other one at clip 1.
        runtime.resetStripScroll = true;
        render(node, runtime);
        restoreCacheState(node, runtime);
        requestAnimationFrame(() => syncDomHeight(node, runtime, true));
    });

    const motionButton = document.createElement("button");
    motionButton.title = "Toggle Ref2VA Motion Context";
    motionButton.addEventListener("click", async (e) => {
        e.preventDefault();
        if (projectBusy(runtime) || runtime.state?.generation_mode === "fl2va") return;

        const nextMotionContext = runtime.state?.motion_context === false;
        const sourceActive = Boolean(runtime.continueVideoSocketConnected || activeContinueVideoDescriptor(runtime));
        let bootstrap = null;

        if (sourceActive) {
            try {
                await invalidateContinueVideoModeCaches(
                    node,
                    runtime,
                    "ref2va",
                    nextMotionContext,
                );
            } catch (error) {
                runtime.statusText = "Clip 0 Motion mode switch failed";
                render(node, runtime);
                alert(String(error?.message || error));
                return;
            }
            invalidateAllGeneratedStateForContinueModeSwitch(runtime);
            runtime.state.motion_context = nextMotionContext;
            for (const clip of runtime.state.clips || []) clip.validated = false;
        } else {
            snapshotModeValidation(runtime);
            const targetKey = validationStateKey("ref2va", nextMotionContext);
            const hasTargetSnapshot = runtime?.modeValidationState?.[targetKey] instanceof Map;
            bootstrap = await bootstrapRef2vaMotionToggleCache(node, runtime, nextMotionContext);
            if (bootstrap?.bootstrapped && !hasTargetSnapshot) {
                seedModeValidationFromCurrent(runtime, "ref2va", nextMotionContext);
            }

            runtime.state.motion_context = nextMotionContext;
            // Motion ON and OFF keep separate physical caches, but the first
            // switch without Clip 0 may inherit the existing rendered timeline.
            if (!restoreModeValidation(runtime)) {
                for (const clip of runtime.state.clips) clip.validated = false;
            }
            runtime.cachedClipIds = new Set();
            runtime.validatedClipIds = new Set();
            runtime.computedIndices = new Set();
            runtime.computedClipIds = new Set();
            runtime.checkpointActive = false;
            runtime.checkpointInterrupted = false;
            runtime.checkpointSnapshotCount = 0;
            runtime.cachedCount = 0;
            runtime.validatedCount = validatedPrefixFromState(runtime.state);
            runtime.cacheStateRestored = false;
        }

        motionContextWidget.value = runtime.state.motion_context !== false;
        if (sourceActive) {
            runtime.statusText = "Clip 0 kept • Motion mode changed • all generated clips invalidated";
        } else if (bootstrap?.error) {
            runtime.statusText = `Motion toggle cache bootstrap failed: ${bootstrap.error}`;
        }
        updateHidden(node, runtime);
        captureNativeWorkflowState(node, runtime);
        render(node, runtime);
        restoreCacheState(node, runtime);
        requestAnimationFrame(() => syncDomHeight(node, runtime, true));
    });

    const invalidateRefineUi = (message) => {
        for (const clip of runtime?.state?.clips || []) clip.validated = false;
        for (const list of Object.values(runtime?.state?.mode_clips || {})) {
            if (Array.isArray(list)) for (const clip of list) clip.validated = false;
        }
        if (runtime) {
            runtime.modeValidationState = {};
            runtime.cachedClipIds = new Set();
            runtime.validatedClipIds = new Set();
            runtime.computedIndices = new Set();
            runtime.computedClipIds = new Set();
            runtime.cachedCount = 0;
            runtime.validatedCount = 0;
            runtime.cacheStateRestored = false;
            runtime.statusText = message || "Refine settings changed • generated clips invalidated";
            updateHidden(node, runtime);
            render(node, runtime);
            requestAnimationFrame(() => syncDomHeight(node, runtime, true));
        }
    };

    const refineButton = document.createElement("button");
    refineButton.title = "Toggle direct latent upscale + H3 refine generation";
    refineButton.style.fontWeight = "700";
    refineButton.addEventListener("click", (e) => {
        e.preventDefault();
        if (projectBusy(runtime)) return;
        const next = !boolValue(refineEnabledWidget.value, false);
        if (next && (runtime.continueVideoSocketConnected || activeContinueVideoDescriptor(runtime))) {
            alert("Latent Refine 3.0 is not yet available with Clip 0 / continue_existing_video.");
            return;
        }
        refineEnabledWidget.value = next;
        runtime.state.refine_enabled = next;
        invalidateRefineUi(next ? "Latent Refine ON • generated clips invalidated" : "Latent Refine OFF • generated clips invalidated");
    });

    const initialRefineSettingsOpen = refineSettingsOpenFromNode(node);
    const refinePanel = document.createElement("details");
    refinePanel.open = initialRefineSettingsOpen;
    refinePanel.style.margin = "0 0 7px";
    refinePanel.style.padding = "7px 9px";
    refinePanel.style.border = "1px solid rgba(191,166,255,.58)";
    refinePanel.style.borderRadius = "8px";
    refinePanel.style.background = "rgba(78,57,128,.22)";
    refinePanel.style.boxShadow = "0 0 0 1px rgba(120,88,185,.10) inset";
    const refineSummary = document.createElement("summary");
    refineSummary.textContent = "⚙  REFINE SETTINGS";
    refineSummary.title = "Scale factor, refine steps and refine denoise";
    refineSummary.style.cursor = "pointer";
    refineSummary.style.fontSize = "12px";
    refineSummary.style.fontWeight = "750";
    refineSummary.style.letterSpacing = ".035em";
    refineSummary.style.padding = "2px 1px";
    refineSummary.style.userSelect = "none";
    const refineControls = document.createElement("div");
    refineControls.style.display = "flex";
    refineControls.style.flexWrap = "wrap";
    refineControls.style.alignItems = "center";
    refineControls.style.gap = "10px 14px";
    refineControls.style.padding = "9px 1px 2px";
    const makeRefineNumber = (labelText, widget, min, max, step) => {
        const label = document.createElement("label");
        label.style.fontSize = "11px";
        label.style.fontWeight = "600";
        label.style.display = "flex";
        label.style.alignItems = "center";
        label.style.gap = "6px";
        label.textContent = labelText;
        const input = document.createElement("input");
        input.type = "number";
        input.min = String(min);
        input.max = String(max);
        input.step = String(step);
        input.value = String(widget.value);
        input.style.width = "72px";
        input.style.height = "24px";
        input.style.boxSizing = "border-box";
        input.style.padding = "2px 5px";
        input.style.border = "1px solid rgba(255,255,255,.20)";
        input.style.borderRadius = "5px";
        input.style.background = "rgba(10,10,10,.50)";
        input.addEventListener("change", () => {
            let value = Number(input.value);
            if (!Number.isFinite(value)) value = Number(widget.value);
            value = Math.max(Number(min), Math.min(Number(max), value));
            if (widget === refineStepsWidget) value = Math.round(value);
            widget.value = value;
            input.value = String(value);
            if (boolValue(refineEnabledWidget.value, false)) invalidateRefineUi();
        });
        label.append(input);
        refineControls.append(label);
        return input;
    };
    const refineScaleInput = makeRefineNumber("Scale", refineScaleWidget, 1.0, 2.0, 0.05);
    const refineStepsInput = makeRefineNumber("Steps", refineStepsWidget, 1, 100, 1);
    const refineDenoiseInput = makeRefineNumber("Denoise", refineDenoiseWidget, 0.01, 1.0, 0.01);
    const refineTargetLabel = document.createElement("span");
    refineTargetLabel.style.fontSize = "11px";
    refineTargetLabel.style.fontWeight = "650";
    refineTargetLabel.style.opacity = ".88";
    refineTargetLabel.style.whiteSpace = "nowrap";
    refineTargetLabel.textContent = "Final video: —";
    refineControls.append(refineTargetLabel);
    refinePanel.append(refineSummary, refineControls);
    refinePanel.addEventListener("toggle", () => {
        if (!runtime || runtime.hydrating || isH3GraphConfiguring()) return;
        persistRefineSettingsOpen(node, runtime, refinePanel.open);
        requestAnimationFrame(() => syncDomHeight(node, runtime, true));
    });

    const add = document.createElement("button");
    add.textContent = "+ Add Clip";
    add.addEventListener("click", (e) => {
        e.preventDefault();
        runtime.state.clips.push(newClip(runtime.state.clips.length));
        updateHidden(node, runtime);
        render(node, runtime);
        requestAnimationFrame(() => {
            navigateCards(runtime, cards.scrollWidth);
        });
    });

    const remove = document.createElement("button");
    remove.textContent = "− Remove Last";
    remove.addEventListener("click", (e) => {
        e.preventDefault();
        if (runtime.state.clips.length <= 1) return;
        runtime.state.clips.pop();
        updateHidden(node, runtime);
        render(node, runtime);
    });

    const newProjectButton = document.createElement("button");
    newProjectButton.textContent = "New Project";
    newProjectButton.title = "Clear all current Extender project data/cache and start with one empty clip; global settings are preserved";
    newProjectButton.addEventListener("click", (e) => {
        e.preventDefault();
        newProject(node, runtime);
    });

    const saveProjectButton = document.createElement("button");
    saveProjectButton.textContent = "Save Project";
    saveProjectButton.title = "Save settings + disk cache as a portable .ext project";
    saveProjectButton.addEventListener("click", (e) => {
        e.preventDefault();
        saveProject(node, runtime);
    });

    const loadProjectButton = document.createElement("button");
    loadProjectButton.textContent = "Load Project";
    loadProjectButton.title = "Load a .ext project into this Extender node";

    const projectFileInput = document.createElement("input");
    projectFileInput.type = "file";
    projectFileInput.accept = ".ext,application/zip,application/octet-stream";
    projectFileInput.style.display = "none";
    projectFileInput.addEventListener("change", async () => {
        const file = projectFileInput.files?.[0];
        projectFileInput.value = "";
        if (file) await loadProjectFile(node, runtime, file);
    });
    loadProjectButton.addEventListener("click", (e) => {
        e.preventDefault();
        if (projectBusy(runtime)) {
            alert("Wait for the current clip generation to finish before loading a project.");
            return;
        }
        projectFileInput.click();
    });

    const interruptButton = document.createElement("button");
    interruptButton.type = "button";
    interruptButton.textContent = "Interrupt";
    interruptButton.title = "Finish the current Full Batch clip, save a resumable checkpoint, then decode the partial preview";
    interruptButton.style.display = "none";
    interruptButton.addEventListener("click", (e) => {
        e.preventDefault();
        requestFullBatchInterrupt(node, runtime);
    });

    const counter = document.createElement("span");
    counter.style.fontSize = "11px";
    counter.style.opacity = ".8";

    const status = document.createElement("span");
    status.style.fontSize = "11px";
    status.style.opacity = ".72";
    status.style.marginLeft = "auto";
    status.style.whiteSpace = "nowrap";
    status.style.overflow = "hidden";
    status.style.textOverflow = "ellipsis";
    status.style.maxWidth = "55%";

    toolbar.append(
        modeButton, motionButton, refineButton, add, remove, newProjectButton,
        saveProjectButton, loadProjectButton, interruptButton, counter, status,
        projectFileInput,
    );

    const refFileInput = document.createElement("input");
    refFileInput.type = "file";
    refFileInput.accept = "image/*,.png,.jpg,.jpeg,.webp,.bmp,.tif,.tiff";
    refFileInput.style.display = "none";

    const frameFileInput = document.createElement("input");
    frameFileInput.type = "file";
    frameFileInput.accept = "image/*,.png,.jpg,.jpeg,.webp,.bmp,.tif,.tiff";
    frameFileInput.style.display = "none";

    const refsSection = document.createElement("div");
    refsSection.style.height = `${REF_SECTION_HEIGHT}px`;
    refsSection.style.minWidth = "0";
    refsSection.style.flex = `0 0 ${REF_SECTION_HEIGHT}px`;
    refsSection.style.boxSizing = "border-box";
    refsSection.style.marginBottom = "7px";

    const refsHeader = document.createElement("div");
    refsHeader.textContent = "REFERENCE IMAGES — double-click a thumbnail to edit";
    refsHeader.style.fontSize = "10px";
    refsHeader.style.fontWeight = "600";
    refsHeader.style.opacity = ".75";
    refsHeader.style.height = "13px";
    refsHeader.style.lineHeight = "13px";
    refsHeader.style.marginBottom = "1px";

    const refsRow = document.createElement("div");
    refsRow.style.display = "flex";
    refsRow.style.flexDirection = "row";
    refsRow.style.width = "100%";
    refsRow.style.maxWidth = "100%";
    refsRow.style.minWidth = "0";
    refsRow.style.gap = "7px";
    refsRow.style.overflowX = "auto";
    refsRow.style.overflowY = "hidden";
    refsRow.style.paddingBottom = `${REF_SCROLLBAR_SPACE}px`;
    refsRow.style.boxSizing = "border-box";
    refsRow.style.height = `${REF_SECTION_HEIGHT - 14}px`;
    refsRow.style.scrollbarGutter = "stable";
    refsSection.append(refsHeader, refsRow);

    const cards = document.createElement("div");
    cards.style.display = "flex";
    cards.style.minWidth = "0";
    cards.style.flexDirection = "row";
    cards.style.gap = "9px";
    cards.style.overflowX = "auto";
    cards.style.overflowY = "hidden";
    cards.style.padding = `0 0 ${CARD_SCROLLBAR_SPACE}px 0`;
    cards.style.scrollbarGutter = "stable";
    cards.style.boxSizing = "border-box";
    cards.style.scrollBehavior = "smooth";
    cards.style.height = `${Math.max(340, initialUiMinHeight - 55 - (state?.refine_enabled ? 66 : 0) - REF_SECTION_HEIGHT)}px`;
    cards.style.minHeight = `${cardMinHeightForState(state) + CARD_SCROLLBAR_SPACE}px`;

    root.append(toolbar, refinePanel, refsSection, cards, refFileInput, frameFileInput);

    const restoredValidatedPrefix = validatedPrefixFromState(state);
    const runtime = {
        state,
        jsonWidget,
        refsState,
        refsWidget,
        root,
        toolbar,
        refsSection,
        refsHeader,
        refsRow,
        cards,
        counter,
        status,
        newProjectButton,
        saveProjectButton,
        loadProjectButton,
        interruptButton,
        projectFileInput,
        refFileInput,
        frameFileInput,
        generationModeWidget,
        motionContextWidget,
        refineEnabledWidget,
        refineScaleWidget,
        refineStepsWidget,
        refineDenoiseWidget,
        contextLengthWidget,
        audioContextLengthWidget,
        modeButton,
        motionButton,
        refineButton,
        refinePanel,
        refineSettingsOpen: initialRefineSettingsOpen,
        refineScaleInput,
        refineStepsInput,
        refineDenoiseInput,
        refineTargetLabel,
        pendingRefSlot: -1,
        pendingFrameClip: -1,
        pendingFrameKind: "",
        pendingFrameGuideIndex: -1,
        refBusy: false,
        continueVideoSocketConnected: Boolean(findInputEntry(node, "continue_existing_video") && inputConnected(findInputEntry(node, "continue_existing_video").input)),
        continueVideoPreviewMeta: null,
        continueVideoProbeKey: "",
        continueVideoProbeEpoch: 0,
        continueVideoProbeBusy: false,
        suppressContinueVideoDisconnectClear: false,
        projectOperationBusy: false,
        projectName: String(node?.properties?.h3_project_name || ""),
        domWidget: null,
        domHeight: UI_MIN_HEIGHT,
        syncingDomHeight: false,
        lastRenderMode: null,
        legacyNodeHeight: null,
        legacyWidthPinInstalled: false,
        legacyWidthOwnDescriptor: null,
        nodes2TimelineObserver: null,
        nodes2ObservedTimelineRow: null,
        nodes2WidgetGridObserver: null,
        nodes2ObservedWidgetGrid: null,
        nodes2WidgetGrid: null,
        // clips_json already preserves the validated flags. Seed the visual state
        // immediately, then replace it with the authoritative disk manifest below.
        cachedCount: restoredValidatedPrefix,
        validatedCount: restoredValidatedPrefix,
        statusText: restoredValidatedPrefix
            ? `Restoring cache | validated ${restoredValidatedPrefix}`
            : "Ready",
        activeClipIndex: -1,
        activePhase: "idle",
        cacheStateRequestRunning: false,
        cacheStateEpoch: 0,
        cacheStateRestored: false,
        expectedResolution: null,
        resolvedWidth: 0,
        resolvedHeight: 0,
        resolutionGuide: "",
        guideSourceWidth: 0,
        guideSourceHeight: 0,
        resolutionFallback: false,
        resolutionMismatch: false,
        manualWidth: Number(
            normalizedManualResolution(state?.manual_resolution)?.width
            || node?.properties?.h3_manual_width
            || getWidget(node, "width")?.value
            || 896
        ),
        manualHeight: Number(
            normalizedManualResolution(state?.manual_resolution)?.height
            || node?.properties?.h3_manual_height
            || getWidget(node, "height")?.value
            || 576
        ),
        applyingResolutionMirror: false,
        resolutionMirrorActive: false,
        resolutionCallbacksInstalled: false,
        // True only after an explicit .ext Load has imposed its archived
        // geometry. Any user resolution edit clears it; editing megapixels
        // also switches straight back to Auto because MP has no Manual meaning.
        projectResolutionLoaded: false,
        // True after a live resolution change has made the on-disk cache stale.
        // The backend clears/rebuilds that cache on the next Queue.
        resolutionInvalidated: false,
        loraNames: [],
        loraListLoading: false,
        loraListLoaded: false,
        loraListError: "",
        cachedClipIds: new Set(),
        validatedClipIds: new Set(),
        computedIndices: new Set(),
        computedClipIds: new Set(),
        checkpointActive: false,
        checkpointInterrupted: false,
        checkpointSnapshotCount: 0,
        discardComputedBusy: false,
        interruptRequested: false,
        interruptRequestBusy: false,
        syncingFl2vaScroll: false,
        continuitySignatures: new Map(),
        continuitySignatureRequests: new Set(),
        // UI-only textarea state. render() rebuilds cards frequently during a
        // run; keep prompt scroll/caret/focus stable across those rebuilds.
        promptUiState: new Map(),
        modeValidationState: {
            [validationStateKey(state)]: new Map(
                (state.clips || []).map((clip) => [String(clip.id), Boolean(clip.validated)])
            ),
        },
        modeValidationOrder: {
            [validationStateKey(state)]: (state.clips || []).map((clip) => String(clip.id)),
        },
        // True while ComfyUI is reconstructing a serialized graph. The official
        // lifecycle hooks clear this only after native widget restoration has
        // completed; custom controls never serialize a parallel state.
        hydrating: isH3GraphConfiguring(),
        ready: false,
    };

    // Capture UI-only fallback dimensions with the submitted job, before its
    // seeds advance. Do not overwrite the widget or change rendering inputs.
    const oldSerializeValue = jsonWidget.serializeValue;
    jsonWidget.serializeValue = function (...args) {
        const active = node.__h3Extender || runtime;
        const manualResolution = {
            width: Number(active.manualWidth || getWidget(node, "width")?.value || 896),
            height: Number(active.manualHeight || getWidget(node, "height")?.value || 576),
        };
        const attach = (raw) => {
            try {
                const payload = JSON.parse(raw);
                if (!payload || Array.isArray(payload) || typeof payload !== "object") return raw;
                payload.project_manual_resolution = manualResolution;
                return JSON.stringify(payload);
            } catch (_) {
                return raw;
            }
        };
        const raw = oldSerializeValue ? oldSerializeValue.apply(this, args) : this.value;
        return raw && typeof raw.then === "function" ? raw.then(attach) : attach(raw);
    };

    const oldAfterQueued = jsonWidget.afterQueued;
    jsonWidget.afterQueued = function (...args) {
        oldAfterQueued?.apply(this, args);
        // ComfyUI can serialize batch items before the previous ones execute.
        // Prepare the next seeds here so queued prompts have distinct inputs.
        // serializeState also synchronizes the active mode_clips entry; the
        // inactive mode is an independent timeline and must stay untouched.
        for (const clip of runtime.state.clips) {
            if (!clip.validated) advanceSeedAfterGenerate(clip);
        }
        updateHidden(node, runtime);
        render(node, runtime);
    };

    refFileInput.addEventListener("change", async () => {
        const file = refFileInput.files?.[0];
        const slot = Number(runtime.pendingRefSlot);
        refFileInput.value = "";
        runtime.pendingRefSlot = -1;
        if (file && Number.isInteger(slot) && slot >= 0 && slot < MAX_IMAGE_REFS) {
            await uploadReference(node, runtime, slot, file);
        }
    });

    frameFileInput.addEventListener("change", async () => {
        const file = frameFileInput.files?.[0];
        const clipIndex = Number(runtime.pendingFrameClip);
        const kind = String(runtime.pendingFrameKind || "");
        const guideIndex = Number(runtime.pendingFrameGuideIndex);
        frameFileInput.value = "";
        runtime.pendingFrameClip = -1;
        runtime.pendingFrameKind = "";
        runtime.pendingFrameGuideIndex = -1;
        if (file && Number.isInteger(clipIndex) && clipIndex >= 0 && ["first", "last", "guide"].includes(kind)) {
            await uploadClipFrame(node, runtime, clipIndex, kind, file, guideIndex);
        }
    });

    const domWidget = node.addDOMWidget("h3_extender_timeline", "timeline", root, {
        serialize: false,
        hideOnZoom: false,
        // DOMWidgetImpl.computeLayoutSize() is the official size contract.
        // Give Nodes 2.0 a little more intrinsic room, while keeping the old
        // Legacy minimum unchanged.
        getMinHeight: () =>
            globalThis.LiteGraph?.vueNodesMode
                ? nodes2MinHeightForState(runtime.state)
                : uiMinHeightForState(runtime.state),
        getHeight: () => runtime.domHeight,
        afterResize: (resizedNode) => {
            const mode = domWidgetRenderMode(root);
            if (mode === "nodes2") {
                // Nodes 2.0 updates its WidgetGrid row after the resize callback.
                // Wait for Vue's next layout pass, then read the row/wrapper
                // height in syncDomHeight(). No node.size -> getHeight feedback
                // is introduced, so the historical infinite-height bug stays
                // impossible. Legacy does not enter this branch.
                runtime.lastRenderMode = "nodes2";
                requestAnimationFrame(() => {
                    requestAnimationFrame(() => syncDomHeight(resizedNode, runtime, false));
                });
            } else if (mode === "legacy") {
                requestAnimationFrame(() => syncDomHeight(resizedNode, runtime, false));
            } else {
                requestAnimationFrame(() => syncDomHeight(resizedNode, runtime, false));
            }
        },
    });
    runtime.domWidget = domWidget;
    node.__h3Extender = runtime;

    // Install the Legacy width workaround as soon as the widget exists.
    // If the widget is still being re-parented, syncDomHeight() will install it
    // on the first confirmed Legacy layout pass. Nodes 2.0 never enables it.
    if (domWidgetRenderMode(root) === "legacy") {
        setLegacyExtenderWidgetFullWidth(runtime, true);
    }

    // FL2VA uses one horizontal scrollbar only: the card row. First/Last follows
    // it passively, which avoids the feedback/repaint flicker of two synchronized
    // scroll containers while keeping every keyframe aligned with its card.
    cards.addEventListener("scroll", () => syncFl2vaHorizontalScroll(runtime), { passive: true });
    // The user takes over: never resume an older programmatic destination.
    for (const type of ["wheel", "pointerdown", "touchstart", "keydown"]) {
        cards.addEventListener(type, () => { runtime.cardsNavigation = null; }, { passive: true });
    }

    installInvalidationHooks(node, runtime);
    wrapResolutionWidgetCallbacks(node, runtime);
    render(node, runtime);
    refreshLoraNames(node, runtime);

    const oldConfigure = node.onConfigure;
    node.onConfigure = function (info) {
        const result = oldConfigure ? oldConfigure.apply(this, arguments) : undefined;

        // Keep only the legacy resolution migration here. Native ComfyUI
        // configure() already restored clips_json/refs_json/generation_mode by
        // the time loadedGraphNode is emitted; do not shadow that mechanism.
        const savedWidgetValues = Array.isArray(info?.widgets_values) ? info.widgets_values : null;
        const hasSavedResolutionMode = Boolean(
            savedWidgetValues?.some((value) => value === "auto_from_ref" || value === "manual")
        );
        if (savedWidgetValues && !hasSavedResolutionMode) {
            setWidgetValue(this, "resolution_mode", "manual");
        }

        // Direct configure() calls outside a full graph load (copy/paste and a
        // few legacy paths) still hydrate from the native widget values, but no
        // custom serialization is involved.
        if (!isH3GraphConfiguring()) {
            hydrateRuntimeFromNativeWidgets(this, runtime, false);
            runtime.hydrating = false;
            finalizeRuntimeAfterGraphLoad(this, runtime);
        }
        return result;
    };

    requestAnimationFrame(() => {
        requestAnimationFrame(() => {
            if (runtime.hydrating || isH3GraphConfiguring()) return;
            finalizeRuntimeAfterGraphLoad(node, runtime);
        });
    });

    return runtime;
}


function findExtenderNodeByExecutionId(nodeId) {
    const graph = app.graph;
    if (!graph) return null;

    const wanted = String(nodeId);
    for (const node of graph._nodes || []) {
        if (
            String(node?.id) === wanted &&
            (node?.comfyClass === TARGET || node?.type === TARGET)
        ) {
            return node;
        }
    }
    return null;
}

function scrollActiveCard(runtime, index) {
    if (!runtime?.cards || index < 0) return;
    const card = runtime.cards.querySelector(
        `[data-clip-index="${index}"]`
    );
    if (!card) return;

    const left = Math.max(
        0,
        card.offsetLeft -
            Math.max(0, (runtime.cards.clientWidth - card.offsetWidth) / 2)
    );
    navigateCards(runtime, left);
}

// A cancelled/failed ComfyUI execution does not call this node's onExecuted
// callback. Without an explicit terminal-event reset, the last custom progress
// event (usually "sampling") leaves the active card permanently blue until a
// page refresh. ComfyUI exposes official execution_interrupted/error/success
// websocket events, so clear only the transient rendering state when a prompt
// terminates. Cache/validation/card data are deliberately left untouched.
function clearTransientRenderingState(statusText = null) {
    const graph = app.graph;
    if (!graph) return;

    for (const node of graph._nodes || []) {
        if (!(node?.comfyClass === TARGET || node?.type === TARGET)) continue;

        const runtime = node.__h3Extender;
        if (!runtime) continue;

        const wasActive =
            Number(runtime.activeClipIndex) >= 0 ||
            ["preparing", "sampling", "refining", "complete"].includes(
                String(runtime.activePhase || "")
            );
        if (!wasActive) continue;

        runtime.activeClipIndex = -1;
        runtime.activePhase = "idle";
        runtime.interruptRequested = false;
        runtime.interruptRequestBusy = false;
        if (statusText) runtime.statusText = statusText;

        render(node, runtime);
        node.graph?.setDirtyCanvas(true, true);
        if (statusText) {
            // If ComfyUI itself was killed or an execution failed, the backend
            // may still have safely checkpointed every clip completed before
            // the failure. Refresh only card/cache state; never regenerate or
            // replace the preview here.
            setTimeout(() => restoreCacheState(node, runtime), 100);
        }
    }
}

app.registerExtension({
    name: "MiniMaxH3.Extender",

    beforeConfigureGraph() {
        h3GraphConfiguring = true;
        for (const node of app.graph?._nodes || []) {
            if (!(node?.comfyClass === TARGET || node?.type === TARGET)) continue;
            if (node.__h3Extender) node.__h3Extender.hydrating = true;
        }
    },

    loadedGraphNode(node) {
        if (!(node?.comfyClass === TARGET || node?.type === TARGET)) return;
        const runtime = buildUi(node);
        if (!runtime) return;
        runtime.hydrating = true;
        // This hook runs after LGraphNode.configure() restored the native widget
        // values. Hydrate runtime/UI from them, but wait for afterConfigureGraph
        // before touching disk cache/preview state.
        hydrateRuntimeFromNativeWidgets(node, runtime, false);
    },

    afterConfigureGraph() {
        h3GraphConfiguring = false;
        for (const node of app.graph?._nodes || []) {
            if (!(node?.comfyClass === TARGET || node?.type === TARGET)) continue;
            const runtime = buildUi(node);
            if (!runtime) continue;
            finalizeRuntimeAfterGraphLoad(node, runtime);
        }
    },

    setup() {
        // Nodes 2.0 persists workflow drafts on graphChanged with a debounce and
        // current frontends flush that debounce on pagehide. Run our capture in
        // the capture phase so ComfyUI's own pagehide flush serializes the latest
        // hidden widget values even when the user hits F5 immediately after a
        // custom-DOM action.
        if (!window.__h3ExtenderPagehideCaptureInstalled) {
            window.__h3ExtenderPagehideCaptureInstalled = true;
            window.addEventListener("pagehide", () => {
                for (const node of app.graph?._nodes || []) {
                    if (!(node?.comfyClass === TARGET || node?.type === TARGET)) continue;
                    const runtime = node.__h3Extender || null;
                    captureNativeWorkflowState(node, runtime);
                }
            }, true);
        }

        // Official ComfyUI terminal execution events. In particular, pressing
        // Kill/Interrupt raises execution_interrupted and bypasses onExecuted.
        api.addEventListener("execution_interrupted", () => {
            clearTransientRenderingState("Rendering interrupted");
        });
        api.addEventListener("execution_error", () => {
            clearTransientRenderingState("Execution stopped by error");
        });
        // Defensive cleanup: a successful prompt should never leave a stale
        // rendering highlight even if another frontend/backend change prevents
        // the expected node UI callback from arriving.
        api.addEventListener("execution_success", () => {
            clearTransientRenderingState();
        });

        api.addEventListener(PROMPT_PACK_EVENT, ({ detail }) => {
            const node = findExtenderNodeByExecutionId(detail?.node);
            if (!node) return;

            const runtime = buildUi(node);
            if (!runtime || !detail?.clips_json) return;

            runtime.state = mergeActiveStateJson(
                runtime,
                detail.clips_json,
                runtime.state?.generation_mode || "ref2va",
            );
            runtime.jsonWidget.value = serializeState(runtime.state);
            const count = Number(detail?.prompt_count || runtime.state.clips.length || 0);
            const source = String(detail?.source || "External prompt pack");
            runtime.statusText = `${source}: imported ${count} prompt${count === 1 ? "" : "s"} → ${count} clip${count === 1 ? "" : "s"}`;
            updateHidden(node, runtime);
            render(node, runtime);
            syncDomHeight(node, runtime, false);
            node.graph?.setDirtyCanvas(true, true);
        });

        api.addEventListener(REF_PACK_EVENT, ({ detail }) => {
            const node = findExtenderNodeByExecutionId(detail?.node);
            if (!node) return;

            const runtime = buildUi(node);
            if (!runtime || !detail?.refs_json) return;

            runtime.refsWidget.value = String(detail.refs_json);
            runtime.refsState = parseRefsState(detail.refs_json);
            updateRefsHidden(node, runtime);
            const slots = Array.isArray(detail?.imported_slots)
                ? detail.imported_slots.map((value) => Number(value)).filter((value) => Number.isInteger(value) && value >= 1 && value <= MAX_IMAGE_REFS)
                : [];
            const skipped = Array.isArray(detail?.skipped_slots)
                ? detail.skipped_slots.map((value) => Number(value)).filter((value) => Number.isInteger(value) && value >= 1 && value <= MAX_IMAGE_REFS)
                : [];
            const source = String(detail?.source || "External reference pack");
            const parts = [];
            if (slots.length) parts.push(`imported Ref ${slots.join(", ")}`);
            if (skipped.length) parts.push(`ignored local-reserved Ref ${skipped.join(", ")}`);
            runtime.statusText = parts.length
                ? `${source}: ${parts.join(" • ")}`
                : `${source}: synchronized`;
            render(node, runtime);
            node.graph?.setDirtyCanvas(true, true);
        });

        api.addEventListener(PROGRESS_EVENT, ({ detail }) => {
            const node = findExtenderNodeByExecutionId(detail?.node);
            if (!node) return;

            const runtime = buildUi(node);
            if (!runtime) return;

            const index = Number(detail?.clip_index ?? -1);
            runtime.activeClipIndex = Number.isFinite(index) ? index : -1;
            runtime.activePhase = String(detail?.phase || "idle");
            runtime.statusText = String(detail?.message || runtime.statusText || "Ready");

            render(node, runtime);

            if (runtime.activeClipIndex >= 0) {
                requestAnimationFrame(() => {
                    scrollActiveCard(runtime, runtime.activeClipIndex);
                });
            }

            node.graph?.setDirtyCanvas(true, true);
        });
    },

    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== TARGET) return;

        const oldCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = oldCreated ? oldCreated.apply(this, arguments) : undefined;

            // New nodes must start in Auto resolution mode. Older workflows are
            // still migrated to Manual later in onConfigure when they do not
            // contain the v14.25+ resolution widgets.
            setWidgetValue(this, "resolution_mode", "auto_from_ref");

            const runtime = buildUi(this);
            removeLegacyImageRefInputs(this);
            deferDynamicAVReferenceSync(this);
            if (runtime) {
                requestAnimationFrame(() => {
                    requestAnimationFrame(() => syncDomHeight(this, runtime, true));
                });
            }
            return r;
        };

        const oldConnectionsChange = nodeType.prototype.onConnectionsChange;
        nodeType.prototype.onConnectionsChange = function () {
            const result = oldConnectionsChange
                ? oldConnectionsChange.apply(this, arguments)
                : undefined;
            // LiteGraph mutates link target slots during the callback; defer the
            // socket grow/shrink pass until that mutation has completed.
            deferDynamicAVReferenceSync(this);
            const runtime = this.__h3Extender;
            if (runtime) {
                setTimeout(() => refreshContinueVideoSocketState(this, runtime), 0);
            }
            return result;
        };

        const oldExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            if (oldExecuted) oldExecuted.apply(this, arguments);
            const runtime = buildUi(this);
            if (!runtime) return;

            const info = message?.h3_extender_state?.[0];
            if (!info) return;

            const mode = info.generation_mode || runtime.state.generation_mode || "ref2va";
            const nextSeeds = new Map(
                (runtime.state.mode_clips?.[mode] || [])
                    .filter((clip) => !clip.validated)
                    .map((clip) => [clip.id, { seed: clip.seed, seed_mode: clip.seed_mode }]),
            );
            if (info.clips_json) {
                runtime.state = mergeActiveStateJson(
                    runtime,
                    info.clips_json,
                    info.generation_mode || runtime.state?.generation_mode || "ref2va",
                );
            }
            // The backend already returns Clip 0 explicitly in h3_extender_state.
            // Consume that authoritative descriptor directly instead of relying
            // only on the indirect clips_json round-trip. This also guarantees
            // the card is restored after Queue if the metadata-only frontend
            // probe was unavailable or failed.
            applyExecutedContinueVideoDescriptor(runtime, info);
            if (info.generation_mode) {
                activateModeState(
                    runtime.state,
                    String(info.generation_mode) === "fl2va" ? "fl2va" : "ref2va",
                );
                if (runtime.generationModeWidget) runtime.generationModeWidget.value = runtime.state.generation_mode;
            }
            if (Object.prototype.hasOwnProperty.call(info, "motion_context")) {
                runtime.state.motion_context = boolValue(info.motion_context, true);
                if (runtime.motionContextWidget) runtime.motionContextWidget.value = runtime.state.motion_context;
            }
            if (info.refs_json) {
                runtime.refsWidget.value = info.refs_json;
                runtime.refsState = parseRefsState(info.refs_json);
            }
    
            const generated = Array.isArray(info.generated) ? info.generated : [];
            for (const [i, clip] of runtime.state.clips.entries()) {
                if (clip.validated) continue;
                const next = nextSeeds.get(clip.id);
                if (next && next.seed_mode === clip.seed_mode) {
                    // Completion may describe an older queued run. Keep the
                    // seeds already prepared by afterQueued, including clips
                    // that this execution did not reach.
                    clip.seed = next.seed;
                } else if (generated.some((index) => Number(index) === i + 1)) {
                    // A backend-imported clip may not have existed at queue time.
                    advanceSeedAfterGenerate(clip);
                }
            }
            runtime.jsonWidget.value = serializeState(runtime.state);

            // Defer clips_json persistence until checkpoint state is known below.
            // Random/increment/decrement seed modes change the hash after queueing;
            // fixed seed needs the resumable nonce added after an interruption.
            let persistExecutionState = generated.length > 0;

            runtime.cachedCount = Number(info.cached_count || 0);
            runtime.validatedCount = Number(info.validated_count || 0);
            runtime.cachedClipIds = new Set(Array.isArray(info.cached_clip_ids) ? info.cached_clip_ids.map(String) : []);
            runtime.validatedClipIds = new Set(Array.isArray(info.validated_clip_ids) ? info.validated_clip_ids.map(String) : []);
            if (String(runtime.state?.generation_mode || "ref2va") === "ref2va" && runtime.state?.motion_context !== false) {
                const returnedOrder = Array.isArray(info.cached_clip_ids) ? info.cached_clip_ids.map(String) : [];
                runtime.state.causal_lineage = returnedOrder.length
                    ? returnedOrder
                    : (runtime.state.clips || []).slice(0, Number(info.cached_count || 0)).map((clip) => String(clip.id));
            }
            runtime.computedIndices = new Set(
                Array.isArray(info.computed_indices)
                    ? info.computed_indices.map((value) => Number(value)).filter((value) => Number.isInteger(value) && value >= 0)
                    : []
            );
            runtime.computedClipIds = new Set(
                Array.isArray(info.computed_clip_ids) ? info.computed_clip_ids.map(String) : []
            );
            runtime.checkpointActive = Boolean(info.checkpoint_active);
            runtime.checkpointInterrupted = Boolean(info.checkpoint_interrupted);
            runtime.checkpointSnapshotCount = Number(info.checkpoint_snapshot_count || 0);
            if (runtime.checkpointActive || runtime.checkpointInterrupted) {
                // A stopped Full Batch is a completed ComfyUI node execution.
                // With fixed per-clip seeds the visible generation inputs may be
                // byte-identical, so force one harmless native-widget hash change
                // to guarantee the next Queue actually resumes the checkpoint.
                runtime.state.resume_nonce = `${Date.now()}_${Math.random().toString(36).slice(2, 10)}`;
                persistExecutionState = true;
            } else if (runtime.state.resume_nonce) {
                // Successful completion no longer needs the transaction nonce.
                runtime.state.resume_nonce = "";
                persistExecutionState = true;
            }
            if (persistExecutionState) {
                updateHidden(this, runtime);
            }
            runtime.continuitySignatures = new Map(
                Object.entries(info?.continuity_signatures || {}).map(([key, value]) => [String(key), String(value || "")]).filter(([, value]) => Boolean(value))
            );
            snapshotModeValidation(runtime);
            runtime.resolvedWidth = Number(info.resolved_width || 0);
            runtime.resolvedHeight = Number(info.resolved_height || 0);
            runtime.resolutionGuide = String(info.resolution_guide || "");
            runtime.guideSourceWidth = Number(info.resolution_guide_width || 0);
            runtime.guideSourceHeight = Number(info.resolution_guide_height || 0);
            runtime.resolutionFallback = Boolean(info.resolution_fallback);
            runtime.resolutionMismatch = Boolean(info.resolution_mismatch);
            if (runtime.resolvedWidth > 0 && runtime.resolvedHeight > 0) {
                // Backend execution is authoritative. After a resolution-change
                // run, this becomes the new baseline for future invalidation.
                runtime.expectedResolution = {
                    width: runtime.resolvedWidth,
                    height: runtime.resolvedHeight,
                };
                runtime.resolutionInvalidated = false;
            }
            runtime.activeClipIndex = -1;
            runtime.activePhase = "idle";
            runtime.interruptRequested = false;
            runtime.interruptRequestBusy = false;
            runtime.statusText = String(info.status || "Ready");
            if (runtime.resolutionMismatch && Number(info.cache_width || 0) > 0) {
                runtime.statusText +=
                    ` | WARNING cache ${Number(info.cache_width)}x${Number(info.cache_height)} differs`;
            }
            syncResolutionMirror(this, runtime);
            render(this, runtime);
            syncDomHeight(this, runtime, false);
        };
    },
});
