import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const TARGET = "MiniMaxH3MotionContextDiskFinalDecode";
const DISK_JOIN_TARGET = "MiniMaxH3MotionContextDiskJoin";
const EXTENDER_TARGET = "MiniMaxH3Extender";

let h3PreviewGraphConfiguring = false;

function ensureSavePreviewButtonStyle() {
    if (document.getElementById("h3-save-preview-button-style")) return;
    const style = document.createElement("style");
    style.id = "h3-save-preview-button-style";
    style.textContent = `
        .h3-save-preview-button {
            height: 22px;
            min-width: 118px;
            padding: 0 14px;
            border: 1px solid rgba(120, 220, 160, 0.72);
            border-radius: 5px;
            background: linear-gradient(180deg, rgba(51, 145, 92, 0.96), rgba(35, 108, 70, 0.96));
            color: #ffffff;
            font-size: 10px;
            font-weight: 700;
            letter-spacing: 0.35px;
            line-height: 20px;
            cursor: pointer;
            box-shadow: 0 1px 4px rgba(0, 0, 0, 0.35);
            transition: filter 100ms ease, transform 100ms ease, opacity 100ms ease;
        }
        .h3-save-preview-button:hover:not(:disabled) {
            filter: brightness(1.18);
        }
        .h3-save-preview-button:active:not(:disabled) {
            transform: translateY(1px);
        }
        .h3-save-preview-button:disabled {
            border-color: rgba(255, 255, 255, 0.20);
            background: rgba(70, 70, 70, 0.88);
            color: rgba(255, 255, 255, 0.55);
            cursor: default;
            box-shadow: none;
            opacity: 0.78;
        }
    `;
    document.head.appendChild(style);
}

function stripFinalDecodeOutputs(node) {
    if (!node) return;

    // Old workflows may still serialize the nine historical Final Decode
    // outputs. Since v3.0.7 the node intentionally exposes exactly two
    // outputs: the native VIDEO plus the VIDEO_EDITOR_BATCH bridge. Remove
    // only legacy sockets and preserve one socket of each supported type.
    let keptVideo = false;
    let keptEditorBatch = false;
    for (let index = (node.outputs?.length || 0) - 1; index >= 0; index--) {
        const output = node.outputs[index];
        const outputType = String(output?.type || "").toUpperCase();
        const outputName = String(output?.name || "").toLowerCase();
        const isVideo = outputType === "VIDEO" || outputName === "video";
        const isEditorBatch =
            outputType === "VIDEO_EDITOR_BATCH" || outputName === "editor_batch";

        if (isEditorBatch && !keptEditorBatch) {
            keptEditorBatch = true;
            output.name = "editor_batch";
            output.type = "VIDEO_EDITOR_BATCH";
            continue;
        }

        if (isVideo && !keptVideo) {
            keptVideo = true;
            // Normalize workflows that may have restored an older label.
            output.name = "video";
            output.type = "VIDEO";
            continue;
        }

        if (typeof node.removeOutput === "function") {
            node.removeOutput(index);
        } else {
            node.outputs.splice(index, 1);
        }
    }

    // Defensive recovery for workflow/configure paths where LiteGraph restored
    // legacy sockets after the Python node definition was applied. Keep the
    // Python RETURN_TYPES order: VIDEO first, VIDEO_EDITOR_BATCH second.
    if (!keptVideo && typeof node.addOutput === "function") {
        node.addOutput("video", "VIDEO");
    }
    if (!keptEditorBatch && typeof node.addOutput === "function") {
        node.addOutput("editor_batch", "VIDEO_EDITOR_BATCH");
    }

    node.graph?.setDirtyCanvas(true, true);
}

function isDiskJoin(node) {
    return (
        node?.comfyClass === DISK_JOIN_TARGET ||
        node?.type === DISK_JOIN_TARGET
    );
}

function getWidget(node, name) {
    return node?.widgets?.find((w) => w?.name === name);
}

function hideCompatibilityWidget(node, name) {
    const widget = getWidget(node, name);
    if (!widget || widget.__h3CompatibilityHidden) return;

    // Keep the widget in node.widgets so legacy widgets_values arrays retain
    // their original positional layout, but remove it from both legacy canvas
    // layout and Nodes 2.0 DOM rendering. Its backend value is ignored.
    widget.__h3CompatibilityHidden = true;
    widget.hidden = true;
    widget.computeSize = () => [0, -4];
    try { widget.type = "converted-widget"; } catch (_) {}
    for (const element of [widget.element, widget.inputEl, widget.domWidget?.element]) {
        if (element?.style) element.style.display = "none";
    }
    node?.graph?.setDirtyCanvas(true, true);
}

function isFalseValue(value) {
    return value === false || value === 0 || value === "false";
}

function setValidatedFalse(node) {
    const widget = getWidget(node, "validated");
    if (!widget) return false;

    if (!isFalseValue(widget.value)) {
        // Do NOT invoke its callback here: the recursive graph traversal below
        // already propagates invalidation and avoids callback recursion.
        widget.value = false;
        node.graph?.setDirtyCanvas(true, true);
        return true;
    }
    return false;
}

function downstreamDiskJoins(node) {
    const graph = node?.graph || app.graph;
    if (!graph) return [];

    const output = node?.outputs?.find((o) => o?.name === "cache");
    const links = output?.links || [];
    const result = [];

    for (const linkId of links) {
        const link = graph.links?.[linkId];
        if (!link) continue;

        const target = graph.getNodeById?.(link.target_id);
        if (target && isDiskJoin(target)) {
            result.push(target);
        }
    }
    return result;
}

function invalidateDownstream(node) {
    const visited = new Set();

    function walk(current) {
        for (const next of downstreamDiskJoins(current)) {
            const key = next.id ?? next;
            if (visited.has(key)) continue;
            visited.add(key);

            setValidatedFalse(next);
            walk(next);
        }
    }

    walk(node);
    node?.graph?.setDirtyCanvas(true, true);
}

function installValidationCascade(node) {
    if (!node || node.__h3ValidationCascadeInstalled) return;

    const widget = getWidget(node, "validated");
    if (!widget) {
        // Widgets can finish materializing just after onNodeCreated.
        requestAnimationFrame(() => installValidationCascade(node));
        return;
    }

    const originalCallback = widget.callback;

    widget.callback = function (value) {
        const result = originalCallback
            ? originalCallback.apply(this, arguments)
            : undefined;

        // If clip N is invalidated, clips N+1... are no longer valid because
        // their Motion Context depended on the old version of clip N.
        if (isFalseValue(value)) {
            invalidateDownstream(node);
        }

        return result;
    };

    node.__h3ValidationCascadeInstalled = true;
}


const PLAYER_MIN_WIDTH = 380;
const PLAYER_MIN_HEIGHT = 227;
const LABEL_HEIGHT = 22;
const PREVIEW_HEADER_GAP = 7;
const BOTTOM_PAD = 14;

function previewDomRenderMode(element) {
    const LG = globalThis.LiteGraph;
    const hasModeFlag = typeof LG?.vueNodesMode === "boolean";
    if (!element?.isConnected) return "pending";

    const insideVueRow = Boolean(element.closest?.(".lg-node-widget"));
    if (hasModeFlag) {
        if (LG.vueNodesMode && !insideVueRow) return "pending";
        if (!LG.vueNodesMode && insideVueRow) return "pending";
        return LG.vueNodesMode ? "nodes2" : "legacy";
    }
    return insideVueRow ? "nodes2" : "legacy";
}

function setLegacyPreviewWidgetFullWidth(state, enabled) {
    const widget = state?.widget;
    if (!widget) return;

    if (enabled) {
        if (state.legacyWidthPinInstalled) return;
        try {
            state.legacyWidthOwnDescriptor = Object.getOwnPropertyDescriptor(widget, "width") || null;
            Object.defineProperty(widget, "width", {
                configurable: true,
                enumerable: state.legacyWidthOwnDescriptor?.enumerable ?? true,
                get: () => undefined,
                set: () => {},
            });
            state.legacyWidthPinInstalled = true;
        } catch (_) {
            // Best-effort workaround for the upstream Legacy DOM-widget width bug.
        }
        return;
    }

    if (!state.legacyWidthPinInstalled) return;
    try {
        const previous = state.legacyWidthOwnDescriptor;
        if (previous) Object.defineProperty(widget, "width", previous);
        else delete widget.width;
    } catch (_) {}
    state.legacyWidthPinInstalled = false;
    state.legacyWidthOwnDescriptor = null;
}

function previewHeightIsPoisoned(height, minimumHeight) {
    const h = Number(height);
    if (!Number.isFinite(h) || h <= 0) return false;
    return h > Math.max(1400, Number(minimumHeight || 0) * 4);
}

function mediaUrl(info) {
    const params = new URLSearchParams();
    params.set("filename", info.filename || "");
    params.set("type", info.type || "temp");
    params.set("subfolder", info.subfolder || "");
    return api.apiURL("/view?" + params.toString());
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

function cssColorFilter(value) {
    const c = normalizeColorAdjustment(value);
    return `saturate(${c.saturation}%) contrast(${c.contrast}%) brightness(${c.brightness}%)`;
}

function colorAdjustmentAtTime(timeline, time) {
    const t = Number(time || 0);
    for (const item of timeline || []) {
        const start = Number(item?.start || 0);
        const end = Number(item?.end || start);
        if (t >= start && t < end) return item?.adjustment || null;
    }
    return null;
}

function syncPreviewColorFilter(state) {
    if (!state?.video) return;
    const adjustment = colorAdjustmentAtTime(state.colorTimeline, state.video.currentTime);
    state.video.style.filter = adjustment ? cssColorFilter(adjustment) : "none";
}


function findUpstreamExtenderNode(node) {
    const graph = node?.graph || app.graph;
    if (!graph) return null;
    const cacheInput = (node.inputs || []).find((input) => input?.name === "cache");
    const linkId = cacheInput?.link;
    if (linkId == null) return null;
    const link = graph.links?.[linkId];
    if (!link) return null;
    const origin = graph.getNodeById?.(link.origin_id)
        || (graph._nodes || []).find((n) => String(n?.id) === String(link.origin_id));
    if (!origin) return null;
    if (origin?.comfyClass === EXTENDER_TARGET || origin?.type === EXTENDER_TARGET) return origin;
    return null;
}

function findUpstreamExtenderId(node) {
    return findUpstreamExtenderNode(node)?.id ?? null;
}

function boolValue(value, defaultValue = true) {
    if (value === undefined || value === null || value === "") return Boolean(defaultValue);
    if (value === false || value === 0) return false;
    const text = String(value).trim().toLowerCase();
    if (["false", "0", "off", "no"].includes(text)) return false;
    if (["true", "1", "on", "yes"].includes(text)) return true;
    return Boolean(value);
}

function upstreamGenerationMode(node) {
    const origin = findUpstreamExtenderNode(node);

    // Native serialized widgets are authoritative in Nodes 2.0. Prefer them
    // over the custom runtime so preview restore can never follow a transient
    // UI state left over from node construction.
    const clipsWidget = (origin?.widgets || []).find((w) => w?.name === "clips_json");
    if (typeof clipsWidget?.value === "string") {
        try {
            const parsed = JSON.parse(clipsWidget.value);
            const persisted = String(parsed?.generation_mode || "").toLowerCase();
            if (persisted === "fl2va" || persisted === "ref2va") return persisted;
        } catch (_) {}
    }

    const widget = (origin?.widgets || []).find((w) => w?.name === "generation_mode");
    const widgetMode = String(widget?.value || "").toLowerCase();
    if (widgetMode === "fl2va" || widgetMode === "ref2va") return widgetMode;

    const runtimeMode = String(origin?.__h3Extender?.state?.generation_mode || "").toLowerCase();
    return runtimeMode === "fl2va" ? "fl2va" : "ref2va";
}

function upstreamMotionContext(node) {
    const origin = findUpstreamExtenderNode(node);
    const clipsWidget = (origin?.widgets || []).find((w) => w?.name === "clips_json");
    if (typeof clipsWidget?.value === "string") {
        try {
            const parsed = JSON.parse(clipsWidget.value);
            if (parsed && !Array.isArray(parsed) && Object.prototype.hasOwnProperty.call(parsed, "motion_context")) {
                return boolValue(parsed.motion_context, true);
            }
        } catch (_) {}
    }
    const widget = (origin?.widgets || []).find((w) => w?.name === "motion_context");
    if (widget) return boolValue(widget.value, true);
    return origin?.__h3Extender?.state?.motion_context !== false;
}

function loadPreviewSource(node, state, url, options = null) {
    if (!state?.video) return;

    const video = state.video;
    const autoplayWidget = getWidget(node, "autoplay");
    const rawAutoplay = autoplayWidget?.value;
    const configuredAutoplay = rawAutoplay === true || rawAutoplay === 1 || String(rawAutoplay).toLowerCase() === "true";
    const wantsAutoplay = options?.wasPlaying == null ? configuredAutoplay : Boolean(options.wasPlaying);
    const seekTime = Number.isFinite(options?.seekTime) ? Math.max(0, options.seekTime) : null;

    // Always fetch enough media to paint frame 0 after workflow restore.
    video.preload = "auto";
    video.autoplay = wantsAutoplay;

    // Each source load gets its own token so delayed media events from an older
    // preview cannot pause/play the newly restored preview.
    state.previewLoadToken = Number(state.previewLoadToken || 0) + 1;
    const loadToken = state.previewLoadToken;

    const paintPausedFrame = () => {
        if (state.previewLoadToken !== loadToken) return;
        if (seekTime != null) return;  // Source toggle keeps its previous position.
        try {
            video.pause();
            const target = Number.isFinite(video.duration) && video.duration > 0
                ? Math.min(0.001, Math.max(0, video.duration / 100000))
                : 0.001;
            if (Math.abs(Number(video.currentTime || 0) - target) > 1e-6) {
                video.currentTime = target;
            }
        } catch (_) {}
    };

    let autoplayStarted = false;
    const tryAutoplay = () => {
        if (!wantsAutoplay || autoplayStarted || state.previewLoadToken !== loadToken) return;
        if (video.readyState < 2) return;
        autoplayStarted = true;
        // play() is intentionally attempted only once decoded data exists.
        // Calling it immediately after assigning src can reject during a page
        // restore even when autoplay is enabled for the site.
        const playPromise = video.play();
        if (playPromise?.catch) {
            playPromise.catch(() => {
                autoplayStarted = false;
                // Keep a visible first frame if the browser itself blocks
                // audible autoplay; a later canplay event gets one final try.
                if (video.readyState >= 2) {
                    const retry = () => {
                        if (state.previewLoadToken !== loadToken || !wantsAutoplay || !video.paused) return;
                        video.play().catch(() => {});
                    };
                    video.addEventListener("canplay", retry, { once: true });
                }
            });
        }
    };

    video.addEventListener("loadeddata", () => {
        if (state.previewLoadToken !== loadToken) return;
        if (wantsAutoplay) tryAutoplay();
        else paintPausedFrame();
    }, { once: true });

    video.addEventListener("canplay", () => {
        if (state.previewLoadToken !== loadToken) return;
        if (wantsAutoplay && video.paused) tryAutoplay();
    }, { once: true });

    if (seekTime != null) {
        video.addEventListener("loadedmetadata", () => {
            if (state.previewLoadToken !== loadToken) return;
            const duration = Number(video.duration);
            video.currentTime = Number.isFinite(duration) && duration > 0
                ? Math.min(seekTime, Math.max(0, duration - 1 / Math.max(1, state.currentFps)))
                : seekTime;
        }, { once: true });
    }
    video.src = url;
    video.load();
}

function applyPreviewVariant(node, state, variant, preserveTime = true) {
    const hasUpscale = Boolean(state?.relayVideoInfo?.filename);
    const hasDebug = Boolean(state?.debugVideoInfo?.filename);
    const wanted = hasDebug && variant === "debug" ? "debug" : (hasUpscale && variant === "upscale" ? "upscale" : "original");
    const info = wanted === "debug" ? state.debugVideoInfo : (wanted === "upscale" ? state.relayVideoInfo : state.originalVideoInfo);
    if (!info?.filename) return;
    const previousPosition = preserveTime ? Number(state.video.currentTime || 0) : null;
    const wasPlaying = preserveTime ? !state.video.paused : null;
    state.previewVariant = wanted;
    state.currentVideoInfo = { ...info };
    state.colorTimeline = wanted !== "original" ? [] : (state.originalColorTimeline || []);
    syncPreviewColorFilter(state);
    state.relayButton.style.display = hasUpscale && wanted !== "debug" ? "inline-block" : "none";
    state.relayButton.textContent = wanted === "upscale" ? (state.faceRefineActive ? "FACE REFINE" : "ORIGINAL") : "UPSCALE ×2";
    state.relayButton.title = wanted === "upscale"
        ? (state.faceRefineActive ? "Return to the FaceRefine video" : "Return to the original H3 video")
        : "View the RelayVSR ×2 result";
    state.saveButton.disabled = wanted === "debug" || state.currentVideoInfo?.type === "output";
    loadPreviewSource(node, state, mediaUrl(info) + "&t=" + Date.now(), {
        seekTime: previousPosition,
        wasPlaying,
    });
}

async function restorePreviewOnLoad(node, state, attempt = 0) {
    if (!node || !state || state.liveLoaded || state.restoreLoaded) return;

    const ownerId = findUpstreamExtenderId(node);
    if (ownerId == null) {
        // Workflow links may be restored a little after node.configure().
        if (attempt < 12) {
            setTimeout(() => restorePreviewOnLoad(node, state, attempt + 1), 80);
        }
        return;
    }

    if (state.restoreRequestRunning) return;
    state.restoreRequestRunning = true;

    try {
        const params = new URLSearchParams();
        params.set("owner_id", String(ownerId));
        params.set("final_id", String(node.id));
        const restoreMode = String(state.restoreModeOverride || upstreamGenerationMode(node)) === "fl2va"
            ? "fl2va"
            : "ref2va";
        params.set("mode", restoreMode);
        const restoreMotion = state.restoreMotionOverride == null
            ? upstreamMotionContext(node)
            : Boolean(state.restoreMotionOverride);
        params.set("motion_context", restoreMotion ? "true" : "false");
        const relayWidgetValue = getWidget(node, "relayvsr_x2")?.value;
        const relayEnabled = relayWidgetValue === true || relayWidgetValue === 1
            || String(relayWidgetValue ?? "").trim().toLowerCase() === "true";
        params.set("relay_enabled", relayEnabled ? "true" : "false");
        params.set("relay_detail", String(Number(getWidget(node, "relayvsr_detail")?.value ?? 50)));
        params.set("face_refine_enabled", String(boolValue(getWidget(node,"face_refine_enabled")?.value,false)));

        const response = await fetch(
            api.apiURL("/h3_extender/restored_preview?" + params.toString())
        );
        if (!response.ok) {
            if (attempt < 12) setTimeout(() => restorePreviewOnLoad(node, state, attempt + 1), 120);
            return;
        }

        const payload = await response.json();
        if (!payload?.found || !payload?.video?.filename) {
            // During workflow restore the upstream Extender can finish restoring
            // its FL/REF state a few frames after Final Decode. Retry briefly so
            // we do not permanently miss the preview because the first request
            // looked at the transient/default mode.
            if (attempt < 12) setTimeout(() => restorePreviewOnLoad(node, state, attempt + 1), 120);
            return;
        }
        if (state.liveLoaded) return;

        const clips = Number(payload.clip_count || 0);
        const frames = Number(payload.frame_count || 0);
        const totalClips = Number(payload.project_total_clips || clips);
        const interrupted = Boolean(payload.interrupted);
        state.label.textContent = interrupted
            ? `INTERRUPTED PREVIEW — ${clips}/${totalClips} clips (${frames} frames)`
            : `RESTORED PREVIEW — ${clips} clip${clips === 1 ? "" : "s"} (${frames} frames)`;

        state.debugVideoInfo = null;
        state.faceRefineActive = Boolean(payload.face_refine_ready);
        state.rawVideoInfo = { ...(payload.neutral_video || payload.video) };
        state.originalVideoInfo = { ...payload.video };
        if (state.faceRefineActive) state.label.textContent += " — FACE REFINE";
        state.relayVideoInfo = payload?.relay_video?.filename
            ? { ...payload.relay_video } : null;
        state.previewVariant = state.relayVideoInfo ? "upscale" : "original";
        state.relayButton.style.display = state.relayVideoInfo ? "inline-block" : "none";
        state.relayButton.textContent = state.relayVideoInfo ? (state.faceRefineActive ? "FACE REFINE" : "ORIGINAL") : "UPSCALE ×2";
        state.originalColorTimeline = Array.isArray(payload.color_timeline) ? payload.color_timeline : [];
        state.currentVideoInfo = state.relayVideoInfo ? { ...state.relayVideoInfo } : { ...payload.video };
        state.currentPreviewMeta = {
            clip_count: clips,
            frame_count: frames,
            mode: interrupted ? "interrupted_restored" : "restored",
            interrupted,
            total_clips: totalClips,
        };
        state.currentFps = Number(payload.video?.frame_rate || state.currentFps || 24);
        state.colorTimeline = state.relayVideoInfo ? [] : (Array.isArray(payload.color_timeline) ? payload.color_timeline : []);
        state.saveButton.disabled = state.currentVideoInfo?.type === "output";
        loadPreviewSource(node, state, mediaUrl(state.currentVideoInfo) + "&t=" + Date.now());
        state.restoreLoaded = true;
        state.restoreModeOverride = null;
        state.restoreMotionOverride = null;

        requestAnimationFrame(() => {
            requestAnimationFrame(() => {
                syncPlayerToNode(node, state, true);
            });
        });
    } catch (_) {
        // Startup preview is convenience only; never break workflow loading.
    } finally {
        state.restoreRequestRunning = false;
    }
}

// One DOM widget owns the complete preview area. FaceRefine is a fixed-height
// child, not a second elastic ComfyUI widget row.
function facePreviewExtraHeight(node) {
    return [node?.__h3GlobalSettings, node?.__h3FaceRefine, node?.__h3RelaySettings]
        .reduce((sum, section) => sum + (section ? section.height() + 6 : 0), 0);
}

function previewMinimumHeight(node) {
    return PLAYER_MIN_HEIGHT + facePreviewExtraHeight(node);
}

function syncPlayerToNode(node, state, growNodeIfNeeded = false, retry = 0) {
    if (!node || !state?.widget || state.syncingPlayer) return;

    const mode = previewDomRenderMode(state.box);
    const minH = previewMinimumHeight(node);
    state.box.style.setProperty("--comfy-widget-min-height", `${minH}px`);
    if (mode === "pending") {
        if (retry < 12) {
            requestAnimationFrame(() =>
                syncPlayerToNode(node, state, growNodeIfNeeded, retry + 1)
            );
        }
        return;
    }

    if (mode === "nodes2") {
        // Never carry the Legacy-only width workaround into Nodes 2.0.
        setLegacyPreviewWidgetFullWidth(state, false);

        const currentH = Number(node.size?.[1] || 0);
        const widgetY = Number(state.widget.last_y);
        const fallbackH = Number.isFinite(widgetY) && widgetY > 0
            ? widgetY + minH + BOTTOM_PAD
            : minH + 180;

        // Recover a node that was already poisoned by the old resize feedback
        // loop, but otherwise never write Vue's allocated height back to size.
        if (
            state.lastRenderMode !== "nodes2" &&
            previewHeightIsPoisoned(currentH, fallbackH)
        ) {
            state.syncingPlayer = true;
            try {
                const rememberedLegacyH = Number(state.legacyNodeHeight);
                const targetH = (
                    Number.isFinite(rememberedLegacyH) &&
                    !previewHeightIsPoisoned(rememberedLegacyH, fallbackH)
                )
                    ? Math.max(fallbackH, rememberedLegacyH)
                    : fallbackH;
                const targetW = Math.max(
                    PLAYER_MIN_WIDTH,
                    Number(node.size?.[0] || PLAYER_MIN_WIDTH)
                );
                node.setSize([targetW, targetH]);
            } finally {
                state.syncingPlayer = false;
            }
        }

        state.lastRenderMode = "nodes2";

        // WidgetDOM.vue places the element in a flex child of an auto grid row.
        // Percentage heights are unstable during Nodes 2.0 resize and can make
        // the row collapse until WidgetDOM remounts on page refresh. Preserve an
        // intrinsic minimum and let Vue stretch the player naturally.
        state.box.style.height = "auto";
        state.box.style.minHeight = `${minH}px`;
        state.box.style.maxHeight = "none";
        state.box.style.flex = "1 1 auto";
        state.box.style.overflow = "visible";
        state.video.style.height = "auto";
        state.video.style.minHeight = `${Math.max(80, PLAYER_MIN_HEIGHT - LABEL_HEIGHT - PREVIEW_HEADER_GAP - 4)}px`;
        state.video.style.flex = "1 1 auto";
        return;
    }

    // ComfyUI frontend currently writes the right-panel host width into
    // widget.width in Legacy mode. LiteGraph then stops falling back to the
    // live node width and the DOM preview is clipped to roughly half the node.
    // Keep width undefined only in Legacy so layout always follows node.size[0].
    setLegacyPreviewWidgetFullWidth(state, true);

    const widgetY = Number(state.widget.last_y);

    // LiteGraph only knows the real widget Y after layout/draw.
    if (!Number.isFinite(widgetY) || widgetY <= 0) {
        if (retry < 12) {
            requestAnimationFrame(() =>
                syncPlayerToNode(node, state, growNodeIfNeeded, retry + 1)
            );
        }
        return;
    }

    // Restore the explicit Legacy sizing contract.
    state.box.style.minHeight = "0";
    state.box.style.maxHeight = "none";
    state.box.style.flex = "0 0 auto";
    state.box.style.overflow = "hidden";
    state.video.style.minHeight = "0";
    state.video.style.flex = "0 0 auto";

    state.syncingPlayer = true;
    try {
        let nodeW = Math.max(
            PLAYER_MIN_WIDTH,
            Number(node.size?.[0] || PLAYER_MIN_WIDTH)
        );
        let nodeH = Number(node.size?.[1] || 0);
        const minimumNodeH = widgetY + minH + BOTTOM_PAD;
        const returningFromNodes2 = state.lastRenderMode === "nodes2";

        if (returningFromNodes2) {
            const rememberedLegacyH = Number(state.legacyNodeHeight);
            nodeH = (
                Number.isFinite(rememberedLegacyH) &&
                !previewHeightIsPoisoned(rememberedLegacyH, minimumNodeH)
            )
                ? Math.max(minimumNodeH, rememberedLegacyH)
                : minimumNodeH;
        } else if (
            state.lastRenderMode == null &&
            previewHeightIsPoisoned(nodeH, minimumNodeH)
        ) {
            nodeH = minimumNodeH;
        } else if (growNodeIfNeeded && nodeH < minimumNodeH) {
            nodeH = minimumNodeH;
        }

        if (
            nodeW !== Number(node.size?.[0]) ||
            nodeH !== Number(node.size?.[1])
        ) {
            node.setSize([nodeW, nodeH]);
        }

        const actualH = Number(node.size?.[1] || nodeH);
        const availableH = Math.max(
            minH,
            actualH - widgetY - BOTTOM_PAD
        );

        state.currentHeight = availableH;
        if (!previewHeightIsPoisoned(actualH, minimumNodeH)) {
            state.legacyNodeHeight = actualH;
        }
        state.lastRenderMode = "legacy";
        state.box.style.height = `${availableH}px`;
        state.video.style.height =
            `${Math.max(80, availableH - facePreviewExtraHeight(node) - LABEL_HEIGHT - PREVIEW_HEADER_GAP - 4)}px`;
        node.graph?.setDirtyCanvas(true, true);
    } finally {
        state.syncingPlayer = false;
    }
}

async function saveCurrentPreview(node, state) {
    const info = state?.currentVideoInfo;
    if (!info?.filename || info.type === "output" || state.saveInProgress || state.previewVariant === "debug") return;

    state.saveInProgress = true;
    const button = state.saveButton;
    const oldText = button?.textContent || "SAVE PREVIEW";
    if (button) {
        button.disabled = true;
        button.textContent = "Saving...";
    }

    try {
        let promptData = null;
        try {
            promptData = await app.graphToPrompt();
        } catch (_) {
            // Workflow metadata is still useful even if API-prompt serialization
            // fails for an unrelated custom widget.
        }

        const workflow = promptData?.workflow
            ?? app.graph?.serialize?.()
            ?? null;
        const prompt = promptData?.output ?? null;

        const response = await fetch(api.apiURL("/h3_extender/save_preview"), {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                owner_id: findUpstreamExtenderId(node),
                generation_mode: upstreamGenerationMode(node),
                motion_context: upstreamMotionContext(node),
                filename: info.filename,
                subfolder: info.subfolder || "",
                type: info.type || "temp",
                fps: Number(info.frame_rate || state.currentFps || 24),
                workflow,
                prompt,
            }),
        });
        const payload = await response.json().catch(() => ({}));
        if (!response.ok || !payload?.ok) {
            throw new Error(payload?.error || `Save Preview failed (${response.status}).`);
        }

        if (button) {
            button.textContent = "Saved ✓";
            setTimeout(() => {
                if (!state.saveInProgress && button.textContent === "Saved ✓") {
                    button.textContent = oldText;
                }
            }, 1800);
        }
    } catch (error) {
        console.error("MiniMax H3 Save Preview failed", error);
        if (button) button.textContent = "Save failed";
        alert(`Save Preview failed:\n${error?.message || error}`);
        setTimeout(() => {
            if (!state.saveInProgress && button) button.textContent = oldText;
        }, 1800);
    } finally {
        state.saveInProgress = false;
        if (button) button.disabled = !state.currentVideoInfo?.filename || state.previewVariant === "debug";
    }
}

// FaceRefine uses two append-only native values for prompt/workflow serialization.
// A DOM foldout edits those values without adding positional widgets.
const FACE_FIELDS = [
    ["max_faces",10,1,32,1],
    ["min_face_height",12,4,256,1], ["max_face_height",180,8,1024,1],
    ["confidence",0.20,0.05,0.95,0.05], ["crop_factor",2.2,1.2,3.0,0.05],
    ["window_seconds",4.0,1,15,0.25], ["detect_cuts",true],
    ["denoise",0.25,0.05,1,0.05], ["steps",2,1,100,1],
    ["sampler_name","euler"], ["scheduler","simple"],
    ["seed",42,0,Number.MAX_SAFE_INTEGER,1], ["blend",1,0,1,0.05],
    ["colour_match",1,0,1,0.05], ["debug_face_boxes",false],
];
const FACE_TOOLTIPS = {
    debug_face_boxes: "Temporary diagnostic preview only: yellow boxes show raw YOLO detections, green numbered boxes show faces selected for restoration. The saved video is unaffected.",
    max_faces: "Maximum face tracks per shot. Up to five largest eligible faces are selected first, then the remaining slots use the restoration score. Higher values may require more sampling passes.",
    min_face_height: "Minimum detected face height in source-video pixels. Lower values include more distant, tiny faces, which may be harder to restore reliably.",
    max_face_height: "Maximum detected face height in source-video pixels. Larger faces are excluded; the correction fades near this limit. Raise it to include closer faces.",
    confidence: "Minimum face-detector confidence. Lower values find more difficult or distant faces but may include false positives. Higher values are more selective.",
    crop_factor: "Crop size relative to detected face height. Higher values keep more surrounding context; lower values crop tighter. Useful to tune artifacts or missing edges around turning heads.",
    window_seconds: "Maximum temporal sampling window in seconds, adjusted to valid H3 frame lengths. Longer windows provide more temporal context but use more memory; shorter windows can help reduce VRAM usage.",
    detect_cuts: "Detect shot changes and reset face tracking and temporal context at cuts. Recommended for videos containing multiple shots.",
    denoise: "Strength of H3 restoration. Lower values preserve the original identity and appearance; higher values can repair stronger distortions but may alter faces or reduce temporal consistency.",
    steps: "Number of FaceRefine sampling steps, independent of generation steps. Match the connected H3 model and LoRA; more steps take longer and do not always improve quality.",
    sampler_name: "ComfyUI sampling algorithm used for FaceRefine. Choose a sampler compatible with the connected H3 model and LoRA.",
    scheduler: "Noise schedule used for FaceRefine, independent of the generation SIGMAS. Changes how denoising is distributed over the sampling steps.",
    seed: "Seed for atlas sampling noise. Keep it fixed for repeatable comparisons with the same inputs and settings; changing it can change the restored details.",
    blend: "Opacity of the restored face regions over the original frames. 0 skips FaceRefine processing, 1 applies the full correction; intermediate values soften the effect.",
    colour_match: "Strength of colour matching between restored face patches and the original frames. 0 disables matching; 1 applies full matching to help preserve the original lighting and colours.",
};
const FACE_DEFAULTS = Object.fromEntries(FACE_FIELDS.map(([key,value]) => [key,value]));
function faceSettings(node) {
    try {
        const raw = JSON.parse(getWidget(node,"face_refine_settings")?.value || "{}");
        return Object.fromEntries(FACE_FIELDS.map(([key, value]) => [key, raw && typeof raw === "object" && !Array.isArray(raw) && Object.hasOwn(raw,key) ? raw[key] : value]));
    } catch (_) { return {...FACE_DEFAULTS}; }
}
function syncFaceDebugPreview(node) {
    const state = node.__h3LivePreview;
    if (!state) return;
    const debug = faceSettings(node).debug_face_boxes === true;
    if (debug && state.debugVideoInfo?.filename && state.previewVariant !== "debug") {
        state.normalVariantBeforeDebug = state.previewVariant;
        applyPreviewVariant(node, state, "debug");
    } else if (!debug && state.previewVariant === "debug") {
        const normal = state.normalVariantBeforeDebug || (state.relayVideoInfo ? "upscale" : "original");
        applyPreviewVariant(node, state, normal);
    }
}
function makeFaceSection(node) {
    const enabled = getWidget(node,"face_refine_enabled");
    const settings = getWidget(node,"face_refine_settings");
    if (!enabled || !settings) return;
    if (node.__h3FaceRefine) { node.__h3FaceRefine.refresh(); return node.__h3FaceRefine; }
    hideCompatibilityWidget(node,"face_refine_enabled");
    hideCompatibilityWidget(node,"face_refine_settings");
    // Hidden values are still actual backend inputs, not merely UI state.
    enabled.serializeValue = () => enabled.value;
    settings.serializeValue = () => settings.value;
    const box = document.createElement("div");
    Object.assign(box.style,{width:"100%",boxSizing:"border-box",padding:"3px",fontSize:"12px",color:"var(--input-text,#ddd)",background:"var(--comfy-input-bg,#292929)",borderRadius:"4px"});
    const header = document.createElement("div");
    Object.assign(header.style,{display:"flex",alignItems:"center",gap:"6px",height:"26px"});
    const fold = document.createElement("button"); fold.type="button";
    fold.title="Expand or collapse FaceRefine settings without changing whether it is enabled";
    Object.assign(fold.style,{flex:"1",textAlign:"left",cursor:"pointer"});
    const toggle = document.createElement("button"); toggle.type="button";
    toggle.title="Enable or disable FaceRefine on the completed video before RelayVSR. Does not regenerate the computed clips.";
    header.append(fold,toggle); box.append(header);
    const content = document.createElement("div");
    Object.assign(content.style,{display:"none",paddingTop:"4px"});
    box.append(content);
    const inputs = new Map();
    const changed = () => { node.graph?.setDirtyCanvas(true,true); node.graph?.change?.(); };
    for (const [key,def,min,max,step] of FACE_FIELDS) {
        const row = document.createElement("label");
        Object.assign(row.style,{display:"flex",alignItems:"center",gap:"6px",height:"25px",justifyContent:"space-between"});
        const text = document.createElement("span"); text.textContent=key;
        row.title = text.title = FACE_TOOLTIPS[key];
        let input;
        if (typeof def === "string") {
            // Use the same choices as the Extender sampler/scheduler widgets where available.
            const other = (node.graph?._nodes || []).find(n => n.comfyClass === "MiniMaxH3Extender" || n.type === "MiniMaxH3Extender");
            const values = other && getWidget(other,key)?.options?.values;
            if (Array.isArray(values) && values.length) {
                input=document.createElement("select");
                for (const value of values) { const opt=document.createElement("option"); opt.value=value; opt.textContent=value; input.append(opt); }
            } else { input=document.createElement("input"); input.type="text"; }
        } else {
            input=document.createElement("input");
            input.type=typeof def === "boolean" ? "checkbox" : "number";
            if (typeof def === "number") { input.min=String(min); input.max=String(max); input.step=String(step); }
        }
        input.title = FACE_TOOLTIPS[key];
        Object.assign(input.style,{maxWidth:"54%",minWidth:"0",color:"var(--input-text,#ddd)",background:"var(--comfy-menu-bg,#222)"});
        row.append(text,input); content.append(row); inputs.set(key,input);
        input.addEventListener("change",()=>{
            const current=faceSettings(node);
            let value=typeof def==="boolean" ? input.checked : typeof def==="number" ? Number(input.value) : input.value;
            if (typeof def==="number") {
                if (!Number.isFinite(value) || input.value.trim()==="") value=current[key];
                else value=Math.min(max,Math.max(min,value));
                if (step===1) value=Math.round(value);
            }
            current[key]=value; settings.value=JSON.stringify(current); refresh(); changed();
            if (key === "debug_face_boxes") syncFaceDebugPreview(node);
        });
    }
    const note=document.createElement("div"); note.textContent="One automatically sized atlas per tracked face. Uses the connected MODEL, CLIP and video VAE.";
    Object.assign(note.style,{fontSize:"10px",opacity:"0.8",lineHeight:"14px",height:"32px",overflow:"hidden"}); content.append(note);
    const reset=document.createElement("button"); reset.type="button"; reset.textContent="Reset FaceRefine settings"; reset.style.height="24px";
    reset.title="Restore all FaceRefine settings to their defaults without changing ON/OFF or the foldout state";
    reset.addEventListener("click",()=>{settings.value=JSON.stringify(FACE_DEFAULTS);refresh();changed();syncFaceDebugPreview(node);}); content.append(reset);
    const collapsedHeight=34, expandedHeight=collapsedHeight+FACE_FIELDS.length*25+60;
    const opened=()=>node.properties?.h3_face_refine_open === true;
    const height=()=>opened()?expandedHeight:collapsedHeight;
    const refresh=()=>{
        const current=faceSettings(node);
        for (const [key,def] of FACE_FIELDS) {
            const input=inputs.get(key);
            if (typeof def==="boolean") input.checked=Boolean(current[key]);
            else {
                if (input.tagName==="SELECT" && !Array.from(input.options).some(opt=>opt.value===String(current[key]))) {
                    const opt=document.createElement("option");opt.value=String(current[key]);opt.textContent=opt.value;input.append(opt);
                }
                input.value=String(current[key]);
            }
        }
        fold.textContent=(opened()?"▾ ":"▸ ")+"Face Refine";
        const on=enabled.value===true || enabled.value===1 || String(enabled.value).toLowerCase()==="true";
        toggle.textContent=on?"ON":"OFF";toggle.style.color=on?"#9cdb9c":"";
        content.style.display=opened()?"block":"none";
        // The parent preview flexbox must never stretch this section, even
        // when the node has been manually resized or restored from a workflow.
        const h = `${height()}px`;
        Object.assign(box.style, {height:h,minHeight:h,maxHeight:h,flex:`0 0 ${h}`,marginBottom:"6px",overflow:"hidden"});
        const state = node.__h3LivePreview;
        if (state) {
            state.box.style.setProperty("--comfy-widget-min-height",`${previewMinimumHeight(node)}px`);
            state.currentHeight = Math.max(previewMinimumHeight(node),state.currentHeight);
            if (previewDomRenderMode(state.box) === "nodes2") state.box.style.minHeight = `${previewMinimumHeight(node)}px`;
        }
    };
    fold.addEventListener("click",()=>{
        const before=height();
        const state=node.__h3LivePreview;
        const previousHeight=state?.currentHeight;
        node.properties ||= {}; node.properties.h3_face_refine_open=!opened(); refresh();
        if (state && previewDomRenderMode(state.box)==="legacy") {
            const delta=height()-before;
            // Update the DOM widget's own size before asking LiteGraph to
            // resize, otherwise its old expanded minimum can prevent shrinking.
            state.currentHeight=Math.max(previewMinimumHeight(node),previousHeight+delta);
            state.box.style.height=`${state.currentHeight}px`;
            node.setSize?.([node.size[0],Math.max(previewMinimumHeight(node),node.size[1]+delta)]);
        }
        changed(); requestAnimationFrame(()=>syncPlayerToNode(node,state,true));
    });
    toggle.addEventListener("click",()=>{enabled.value=!(enabled.value===true || enabled.value===1 || String(enabled.value).toLowerCase()==="true");refresh();changed();});
    node.__h3FaceRefine={box,height,refresh}; refresh(); return node.__h3FaceRefine;
}

// Keep native widgets in their original positions for workflow/prompt compatibility.
const GLOBAL_FIELDS = [
    ["filename_prefix", "text", "Filename prefix for final exports."],
    ["output_directory", "text", "Output subdirectory, relative to ComfyUI/output. Empty uses the default output folder."],
    ["codec", ["H.264", "H.264 CPU (libx264)", "H.265 / HEVC", "FFV1 lossless"], "Video codec. H.264 uses NVENC when available, with CPU fallback; FFV1 is lossless."],
    ["crf", [0,51,1], "Compression quality: lower values preserve more detail and increase file size. Ignored for lossless FFV1."],
    ["preset", ["ultrafast","superfast","veryfast","faster","fast","medium","slow"], "Encoding speed/efficiency tradeoff; slower presets can improve compression."],
    ["audio_bitrate", ["128k","192k","256k","320k"], "Audio encoding bitrate."],
    ["autoplay", "checkbox", "Automatically play the preview after rendering or loading."],
    ["auto_save_project", "checkbox", "Save a portable .ext project alongside the completed Full Batch video."],
    ["save_individual_clips", "checkbox", "Export individual final clips alongside the assembled video."],
];
const RELAY_FIELDS = [["relayvsr_detail", [0,100,1], "RelayVSR detail strength in percent: 0 is bicubic-like, 100 applies full generated detail."]];
function makeNativeSettingsSection(node, slot, property, title, fields, toggleName, defaultOpen) {
    if (node[slot]) { node[slot].refresh(); return node[slot]; }
    const widgets = fields.map(([key]) => getWidget(node,key));
    const enabled = toggleName ? getWidget(node,toggleName) : null;
    if (widgets.some(w=>!w) || (toggleName && !enabled)) return;
    for (const widget of [...widgets, ...(enabled?[enabled]:[])]) {
        hideCompatibilityWidget(node,widget.name);
        widget.serializeValue=()=>widget.value;
    }
    const box=document.createElement("div");
    Object.assign(box.style,{width:"100%",boxSizing:"border-box",padding:"3px",fontSize:"12px",color:"var(--input-text,#ddd)",background:"var(--comfy-input-bg,#292929)",borderRadius:"4px"});
    const header=document.createElement("div");
    Object.assign(header.style,{display:"flex",alignItems:"center",gap:"6px",height:"26px"});
    const fold=document.createElement("button"); fold.type="button";
    fold.title=`Expand or collapse ${title} without changing settings`;
    Object.assign(fold.style,{flex:"1",textAlign:"left",cursor:"pointer"});
    header.append(fold); box.append(header);
    const toggle=enabled?document.createElement("button"):null;
    if(toggle){toggle.type="button";toggle.title="Enable or disable the additional RelayVSR ×2 export of the finished video.";header.append(toggle);}
    const content=document.createElement("div"); content.style.paddingTop="4px"; box.append(content);
    const changed=()=>{node.graph?.setDirtyCanvas(true,true);node.graph?.change?.();};
    const opened=()=>node.properties?.[property] ?? defaultOpen;
    const height=()=>34+(opened()?fields.length*25+6:0);
    const inputs=[];
    for(const [i,[key,kind,tip]] of fields.entries()){
        const widget=widgets[i];
        const row=document.createElement("label"), label=document.createElement("span");label.textContent=key;
        Object.assign(row.style,{display:"flex",alignItems:"center",gap:"6px",height:"25px",justifyContent:"space-between"});
        const numeric=Array.isArray(kind)&&typeof kind[0]==="number";
        const choices=Array.isArray(kind)&&!numeric;
        const input=document.createElement(choices?"select":"input");
        if(choices){for(const value of kind){const opt=document.createElement("option");opt.value=value;opt.textContent=value;input.append(opt);}}
        else {input.type=numeric?"number":kind;if(numeric){input.min=String(kind[0]);input.max=String(kind[1]);input.step=String(kind[2]);}}
        row.title=label.title=input.title=tip;
        Object.assign(input.style,{maxWidth:"54%",minWidth:"0",color:"var(--input-text,#ddd)",background:"var(--comfy-menu-bg,#222)"});
        row.append(label,input);content.append(row);inputs.push(input);
        input.addEventListener("change",()=>{
            let value=kind==="checkbox"?input.checked:numeric?Number(input.value):input.value;
            if(numeric){if(!Number.isFinite(value)||input.value.trim()==="")value=widget.value;else value=Math.round(Math.max(kind[0],Math.min(kind[1],value)));}
            widget.value=value;refresh();changed();
        });
    }
    function refresh(){
        for(const [i,[key,kind]] of fields.entries()){
            const input=inputs[i], value=widgets[i].value;
            if(kind==="checkbox")input.checked=boolValue(value,false);
            else {
                if(input.tagName==="SELECT"&&!Array.from(input.options||input.children).some(opt=>opt.value===String(value))){const opt=document.createElement("option");opt.value=String(value);opt.textContent=opt.value;input.append(opt);}
                input.value=String(value??"");
            }
        }
        fold.textContent=(opened()?"▾ ":"▸ ")+title;
        if(toggle){const on=boolValue(enabled.value,false);toggle.textContent=on?"ON":"OFF";toggle.style.color=on?"#9cdb9c":"";}
        content.style.display=opened()?"block":"none";
        const h=`${height()}px`;
        Object.assign(box.style,{height:h,minHeight:h,maxHeight:h,flex:`0 0 ${h}`,marginBottom:"6px",overflow:"hidden"});
        const state=node.__h3LivePreview;
        if(state){const minH=previewMinimumHeight(node);state.box.style.setProperty("--comfy-widget-min-height",`${minH}px`);state.currentHeight=Math.max(minH,state.currentHeight);if(previewDomRenderMode(state.box)==="nodes2")state.box.style.minHeight=`${minH}px`;}
    }
    fold.addEventListener("click",()=>{
        const before=height(),state=node.__h3LivePreview,previousHeight=state?.currentHeight;
        node.properties ||= {};node.properties[property]=!opened();refresh();
        if(state&&previewDomRenderMode(state.box)==="legacy"){
            const delta=height()-before;
            state.currentHeight=Math.max(previewMinimumHeight(node),previousHeight+delta);
            state.box.style.height=`${state.currentHeight}px`;
            node.setSize?.([node.size[0],Math.max(previewMinimumHeight(node),node.size[1]+delta)]);
        }
        changed();requestAnimationFrame(()=>syncPlayerToNode(node,state,true));
    });
    toggle?.addEventListener("click",()=>{enabled.value=!boolValue(enabled.value,false);refresh();changed();});
    node[slot]={box,height,refresh};refresh();return node[slot];
}

function makePlayer(node) {
    const global = makeNativeSettingsSection(node,"__h3GlobalSettings","h3_global_settings_open","Global Settings",GLOBAL_FIELDS,null,true);
    const face = makeFaceSection(node);
    const relay = makeNativeSettingsSection(node,"__h3RelaySettings","h3_relay_settings_open","RelayVSR",RELAY_FIELDS,"relayvsr_x2",false);
    if (node.__h3LivePreview) return node.__h3LivePreview;

    const box = document.createElement("div");
    box.style.width = "100%";
    box.style.height = `${previewMinimumHeight(node)}px`;
    box.style.minHeight = `${previewMinimumHeight(node)}px`;
    box.style.setProperty("--comfy-widget-min-height", `${previewMinimumHeight(node)}px`);
    box.style.boxSizing = "border-box";
    box.style.display = "flex";
    box.style.flexDirection = "column";
    box.style.padding = "4px 0 0 0";
    box.style.background = "transparent";
    box.style.overflow = "hidden";

    const header = document.createElement("div");
    header.style.height = `${LABEL_HEIGHT}px`;
    header.style.minHeight = `${LABEL_HEIGHT}px`;
    header.style.flex = "0 0 auto";
    header.style.display = "flex";
    header.style.alignItems = "center";
    header.style.gap = "8px";
    header.style.marginBottom = `${PREVIEW_HEADER_GAP}px`;
    header.style.overflow = "hidden";

    const label = document.createElement("div");
    label.textContent = "FULL LIVE PREVIEW";
    label.style.fontSize = "11px";
    label.style.opacity = "0.78";
    label.style.height = `${LABEL_HEIGHT}px`;
    label.style.lineHeight = `${LABEL_HEIGHT}px`;
    label.style.margin = "0";
    label.style.whiteSpace = "nowrap";
    label.style.overflow = "hidden";
    label.style.textOverflow = "ellipsis";
    label.style.flex = "1 1 auto";
    label.style.minWidth = "0";

    ensureSavePreviewButtonStyle();
    const saveButton = document.createElement("button");
    saveButton.type = "button";
    saveButton.textContent = "SAVE PREVIEW";
    saveButton.title = "Save the currently assembled preview to ComfyUI output with workflow metadata";
    saveButton.className = "h3-save-preview-button";
    saveButton.disabled = true;
    saveButton.style.flex = "0 0 auto";

    const relayButton = document.createElement("button");
    relayButton.type = "button";
    relayButton.textContent = "UPSCALE ×2";
    relayButton.className = "h3-save-preview-button";
    relayButton.title = "Switch between the completed H3 original and its RelayVSR ×2 result";
    relayButton.style.flex = "0 0 auto";
    relayButton.style.minWidth = "92px";
    relayButton.style.display = "none";
    header.appendChild(label);
    header.appendChild(relayButton);
    header.appendChild(saveButton);

    const video = document.createElement("video");
    video.controls = true;
    video.loop = true;
    video.playsInline = true;
    video.preload = "auto";
    video.style.display = "block";
    video.style.width = "100%";
    video.style.height = `${PLAYER_MIN_HEIGHT - LABEL_HEIGHT - PREVIEW_HEADER_GAP - 4}px`;
    video.style.flex = "1 1 auto";
    video.style.minHeight = "0";
    video.style.objectFit = "contain";
    video.style.background = "#000";
    video.style.borderRadius = "4px";

    if (global) box.appendChild(global.box);
    if (face) box.appendChild(face.box);
    if (relay) box.appendChild(relay.box);
    box.appendChild(header);
    box.appendChild(video);

    const state = {
        box,
        header,
        label,
        saveButton,
        relayButton,
        debugVideoInfo: null,
        video,
        originalVideoInfo: null,
        rawVideoInfo: null,
        faceRefineActive: false,
        relayVideoInfo: null,
        originalColorTimeline: [],
        previewVariant: "original",
        widget: null,
        currentVideoInfo: null,
        currentPreviewMeta: null,
        currentFps: 24,
        colorTimeline: [],
        saveInProgress: false,
        currentHeight: previewMinimumHeight(node),
        syncingPlayer: false,
        lastRenderMode: null,
        legacyNodeHeight: null,
        legacyWidthPinInstalled: false,
        legacyWidthOwnDescriptor: null,
        liveLoaded: false,
        restoreLoaded: false,
        restoreRequestRunning: false,
    };

    video.addEventListener("timeupdate", () => syncPreviewColorFilter(state));
    video.addEventListener("seeked", () => syncPreviewColorFilter(state));
    video.addEventListener("loadedmetadata", () => syncPreviewColorFilter(state));
    if (typeof video.requestVideoFrameCallback === "function") {
        const colorFrameTick = () => {
            if (!box.isConnected) return;
            syncPreviewColorFilter(state);
            video.requestVideoFrameCallback(colorFrameTick);
        };
        video.requestVideoFrameCallback(colorFrameTick);
    }

    const widget = node.addDOMWidget("h3_live_preview", "preview", box, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => previewMinimumHeight(node),
        getHeight: () => state.currentHeight,
        afterResize: (resizedNode) => {
            const mode = previewDomRenderMode(box);
            if (mode === "nodes2") {
                // Current WidgetDOM.vue already stretches its child. Keep only
                // an intrinsic minimum; never write a percentage height back.
                box.style.height = "auto";
                box.style.minHeight = `${previewMinimumHeight(node)}px`;
                box.style.setProperty("--comfy-widget-min-height", `${previewMinimumHeight(node)}px`);
                box.style.maxHeight = "none";
                box.style.flex = "1 1 auto";
                box.style.overflow = "visible";
                video.style.height = "auto";
                video.style.minHeight = `${Math.max(80, PLAYER_MIN_HEIGHT - LABEL_HEIGHT - PREVIEW_HEADER_GAP - 4)}px`;
                video.style.flex = "1 1 auto";
                state.lastRenderMode = "nodes2";
            } else {
                requestAnimationFrame(() =>
                    syncPlayerToNode(resizedNode, state, false)
                );
            }
        },
    });
    state.widget = widget;
    saveButton.addEventListener("click", () => saveCurrentPreview(node, state));
    relayButton.addEventListener("click", () => {
        if (state.previewVariant === "debug") return;
        applyPreviewVariant(node, state, state.previewVariant === "upscale" ? "original" : "upscale");
    });

    node.__h3LivePreview = state;

    const oldRemove = node.onRemoved;
    node.onRemoved = function () {
        setLegacyPreviewWidgetFullWidth(state, false);
        try {
            video.pause();
            video.removeAttribute("src");
            video.load();
        } catch (_) {}

        if (oldRemove) oldRemove.apply(this, arguments);
    };

    // First layout: guarantee minimum useful player size.
    requestAnimationFrame(() => {
        requestAnimationFrame(() => {
            syncPlayerToNode(node, state, true);
        });
    });

    return state;
}

function clearPreviewForNewProject(ownerId) {
    const graph = app.graph;
    if (!graph) return;
    const wanted = String(ownerId);
    for (const node of graph._nodes || []) {
        if (!(node?.comfyClass === TARGET || node?.type === TARGET)) continue;
        if (String(findUpstreamExtenderId(node)) !== wanted) continue;

        const state = makePlayer(node);
        state.liveLoaded = false;
        // The active Extender cache is known to be empty after New Project; do
        // not spend the normal workflow-restore retry window looking for it.
        state.restoreLoaded = true;
        state.restoreRequestRunning = false;
        state.restoreModeOverride = null;
        state.restoreMotionOverride = null;
        state.currentVideoInfo = null;
        state.originalVideoInfo = null;
        state.debugVideoInfo = null;
        state.rawVideoInfo = null;
        state.faceRefineActive = false;
        state.relayVideoInfo = null;
        state.previewVariant = "original";
        state.relayButton.style.display = "none";
        state.currentPreviewMeta = null;
        state.colorTimeline = [];
        state.video.style.filter = "none";
        state.saveButton.disabled = true;
        state.label.textContent = "NEW PROJECT — preview cleared";
        try {
            state.video.pause();
            state.video.removeAttribute("src");
            state.video.load();
        } catch (_) {}
    }
}

function refreshImportedProjectPreview(ownerId, generationMode = null, motionContext = null) {
    const graph = app.graph;
    if (!graph) return;
    const wanted = String(ownerId);
    for (const node of graph._nodes || []) {
        if (!(node?.comfyClass === TARGET || node?.type === TARGET)) continue;
        if (String(findUpstreamExtenderId(node)) !== wanted) continue;

        const state = makePlayer(node);
        state.liveLoaded = false;
        state.restoreLoaded = false;
        state.restoreRequestRunning = false;
        state.restoreModeOverride = String(generationMode || "") === "fl2va"
            ? "fl2va"
            : (String(generationMode || "") === "ref2va" ? "ref2va" : null);
        state.restoreMotionOverride = motionContext == null ? null : boolValue(motionContext, true);
        state.currentVideoInfo = null;
        state.originalVideoInfo = null;
        state.debugVideoInfo = null;
        state.rawVideoInfo = null;
        state.faceRefineActive = false;
        state.relayVideoInfo = null;
        state.previewVariant = "original";
        state.relayButton.style.display = "none";
        state.currentPreviewMeta = null;
        state.colorTimeline = [];
        state.video.style.filter = "none";
        state.saveButton.disabled = true;
        state.label.textContent = "PROJECT LOADED — preview will restore when cached render data is available";
        try {
            state.video.pause();
            state.video.removeAttribute("src");
            state.video.load();
        } catch (_) {}
        restorePreviewOnLoad(node, state);
    }
}

app.registerExtension({
    name: "MiniMaxH3.MotionContext.LivePreview",

    beforeConfigureGraph() {
        h3PreviewGraphConfiguring = true;
    },

    loadedGraphNode(node) {
        if (!(node?.comfyClass === TARGET || node?.type === TARGET)) return;
        stripFinalDecodeOutputs(node);
        hideCompatibilityWidget(node, "fps");
        makePlayer(node);
    },

    afterConfigureGraph() {
        h3PreviewGraphConfiguring = false;
        requestAnimationFrame(() => {
            for (const node of app.graph?._nodes || []) {
                if (!(node?.comfyClass === TARGET || node?.type === TARGET)) continue;
                stripFinalDecodeOutputs(node);
                hideCompatibilityWidget(node, "fps");
                const state = makePlayer(node);
                syncPlayerToNode(node, state, true);
                restorePreviewOnLoad(node, state);
            }
        });
    },

    setup() {
        window.addEventListener("h3-extender-new-project", (event) => {
            const ownerId = event?.detail?.owner_id;
            if (ownerId == null) return;
            clearPreviewForNewProject(ownerId);
        });
        window.addEventListener("h3-extender-source-changed", (event) => {
            const ownerId = event?.detail?.owner_id;
            if (ownerId == null) return;
            // Clip 0 is the root of the causal chain, so any previously shown
            // preview belongs to the old source timeline and must disappear.
            clearPreviewForNewProject(ownerId);
        });
        window.addEventListener("h3-extender-project-loaded", (event) => {
            const ownerId = event?.detail?.owner_id;
            if (ownerId == null) return;
            refreshImportedProjectPreview(
                ownerId,
                event?.detail?.generation_mode,
                event?.detail?.motion_context,
            );
        });
        window.addEventListener("h3-extender-color-updated", (event) => {
            const ownerId = event?.detail?.owner_id;
            const timeline = event?.detail?.color_timeline;
            if (ownerId == null || !Array.isArray(timeline)) return;
            const graph = app.graph;
            for (const node of graph?._nodes || []) {
                if (!(node?.comfyClass === TARGET || node?.type === TARGET)) continue;
                if (String(findUpstreamExtenderId(node)) !== String(ownerId)) continue;
                const state = makePlayer(node);
                const changed = JSON.stringify(state.originalColorTimeline || []) !== JSON.stringify(timeline);
                if (changed && state.debugVideoInfo) {
                    state.debugVideoInfo = null;
                    if (state.previewVariant === "debug") applyPreviewVariant(node,state,"original");
                }
                if (state.faceRefineActive && state.rawVideoInfo?.filename) {
                    state.faceRefineActive = false;
                    state.originalVideoInfo = {...state.rawVideoInfo};
                    state.originalColorTimeline = timeline;
                    state.relayVideoInfo = null;
                    applyPreviewVariant(node,state,"original");
                    state.label.textContent = "ORIGINAL PREVIEW — postprocessing must be rerun";
                }
                state.originalColorTimeline = timeline;
                state.colorTimeline = state.previewVariant !== "original" ? [] : timeline;
                // A fresh manual color edit makes the previously rendered x2
                // movie stale. Do not keep offering it beside the new original.
                if (changed && state.relayVideoInfo?.filename) {
                    state.relayVideoInfo = null;
                    if (state.previewVariant === "upscale") {
                        applyPreviewVariant(node, state, "original");
                    } else {
                        state.relayButton.style.display = "none";
                    }
                }
                syncPreviewColorFilter(state);
            }
        });
    },

    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name === DISK_JOIN_TARGET) {
            const oldJoinCreated = nodeType.prototype.onNodeCreated;

            nodeType.prototype.onNodeCreated = function () {
                const r = oldJoinCreated
                    ? oldJoinCreated.apply(this, arguments)
                    : undefined;

                installValidationCascade(this);

                // One extra frame covers workflows restored from JSON where
                // widgets can be populated just after node creation.
                requestAnimationFrame(() => {
                    installValidationCascade(this);
                });

                return r;
            };

            return;
        }

        if (nodeData.name !== TARGET) return;

        const oldCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = oldCreated
                ? oldCreated.apply(this, arguments)
                : undefined;

            stripFinalDecodeOutputs(this);
            hideCompatibilityWidget(this, "fps");
            const state = makePlayer(this);

            requestAnimationFrame(() => {
                requestAnimationFrame(() => {
                    stripFinalDecodeOutputs(this);
                    hideCompatibilityWidget(this, "fps");
                    syncPlayerToNode(this, state, true);
                    if (!h3PreviewGraphConfiguring) restorePreviewOnLoad(this, state);
                });
            });

            return r;
        };

        // Existing workflow JSON can restore legacy output slots after
        // onNodeCreated. Strip them again immediately after configuration.
        const oldConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const r = oldConfigure
                ? oldConfigure.apply(this, arguments)
                : undefined;

            stripFinalDecodeOutputs(this);
            hideCompatibilityWidget(this, "fps");
            const state = makePlayer(this);
            requestAnimationFrame(() => {
                stripFinalDecodeOutputs(this);
                hideCompatibilityWidget(this, "fps");
                syncPlayerToNode(this, state, true);
                if (!h3PreviewGraphConfiguring) restorePreviewOnLoad(this, state);
            });
            return r;
        };

        const oldExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            if (oldExecuted) oldExecuted.apply(this, arguments);

            const info = message?.h3_video?.[0];
            if (!info?.filename) return;

            const state = makePlayer(this);
            state.liveLoaded = true;
            const meta = message?.h3_preview_info?.[0];

            if (meta?.interrupted) {
                const shown = Number(meta?.preview_clips || meta?.clip || 0);
                const total = Number(meta?.total_clips || shown || 0);
                state.label.textContent =
                    `INTERRUPTED PREVIEW — ${shown}/${total} clips (${meta.preview_frames} frames)`;
            } else if (meta?.mode === "clip_by_clip") {
                const s = Number(meta.seam_shift || 0);
                state.label.textContent =
                    `FULL LIVE PREVIEW — ${meta.total_clips} clip${meta.total_clips > 1 ? "s" : ""} — shift ${s >= 0 ? "+" : ""}${s}`;
            } else if (meta?.mode === "full_batch") {
                state.label.textContent =
                    `FINAL PREVIEW — ${meta.total_clips} clips (${meta.preview_frames} frames)`;
            } else {
                state.label.textContent = "FULL LIVE PREVIEW";
            }

            if (meta?.project_autosave_error) {
                state.label.textContent += " — PROJECT SAVE FAILED";
                state.label.title = String(meta.project_autosave_error);
            } else if (meta?.project_autosave_path) {
                state.label.textContent += " — PROJECT SAVED";
                state.label.title = String(meta.project_autosave_path);
            } else {
                state.label.title = "";
            }

            const faceReady = Boolean(meta?.face_refine_ready);
            if (faceReady) state.label.textContent += " — FACE REFINE";
            if (meta?.face_refine_error) { state.label.textContent += " — FACE REFINE FAILED"; state.label.title=String(meta.face_refine_error); }
            if (meta?.face_refine_warning) { state.label.textContent += " — FACE REFINE PREVIEW UNAVAILABLE"; state.label.title=String(meta.face_refine_warning); }
            if (meta?.individual_clips_error) { state.label.textContent += " — CLIP EXPORT FAILED"; state.label.title=String(meta.individual_clips_error); }
            state.faceRefineActive = faceReady;
            state.rawVideoInfo = { ...(message?.h3_neutral_video?.[0] || info) };
            state.originalVideoInfo = { ...info };
            state.relayVideoInfo = message?.h3_relay_video?.[0]?.filename
                ? { ...message.h3_relay_video[0] } : null;
            state.originalColorTimeline = !faceReady && Array.isArray(meta?.color_timeline) ? meta.color_timeline : [];
            state.previewVariant = state.relayVideoInfo ? "upscale" : "original";
            state.relayButton.style.display = state.relayVideoInfo ? "inline-block" : "none";
            state.relayButton.textContent = state.relayVideoInfo ? (state.faceRefineActive ? "FACE REFINE" : "ORIGINAL") : "UPSCALE ×2";
            state.currentVideoInfo = state.relayVideoInfo ? { ...state.relayVideoInfo } : { ...state.originalVideoInfo };
            state.currentPreviewMeta = {
                clip_count: Number(meta?.preview_clips || meta?.total_clips || 0),
                frame_count: Number(meta?.preview_frames || 0),
                mode: String(meta?.mode || ""),
            };
            state.currentFps = Number(info.frame_rate || state.currentFps || 24);
            state.colorTimeline = state.relayVideoInfo ? [] : state.originalColorTimeline;
            state.debugVideoInfo = message?.h3_face_debug_video?.[0]?.filename ? { ...message.h3_face_debug_video[0] } : null;
            if (state.debugVideoInfo && faceSettings(this).debug_face_boxes) {
                state.normalVariantBeforeDebug = state.previewVariant;
                applyPreviewVariant(this, state, "debug", false);
            } else {
                state.saveButton.disabled = state.currentVideoInfo?.type === "output";
                loadPreviewSource(this, state, mediaUrl(state.currentVideoInfo) + "&t=" + Date.now());
            }

            // Do not reset a node the user already enlarged.
            // Only enforce the minimum if necessary, then fit the player
            // to the CURRENT node height.
            requestAnimationFrame(() => {
                requestAnimationFrame(() => {
                    syncPlayerToNode(this, state, true);
                });
            });
        };
    },
});
