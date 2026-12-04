import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

const source = readFileSync(
    process.env.H3_EXTENDER_SOURCE || new URL("../web/extender.js", import.meta.url),
    "utf8",
).replace(/^import .*;\r?\n/gm, "");

function makeContext() {
    const context = vm.createContext({
        app: { registerExtension() {}, graph: null },
        api: { apiURL(value) { return value; } },
        document: {
            getElementById() { return {}; },
            createElement() { return { dataset: {}, style: { setProperty() {} }, append() {}, addEventListener() {} }; },
        },
        requestAnimationFrame() {},
        alert() {},
        console,
        Set,
        Map,
    });
    vm.runInContext(source, context);
    return context;
}

test("dynamic input reorder keeps every cable attached to its logical input", () => {
    const context = makeContext();

    vm.runInContext(`
        slotLinks = new Map();
        graphLinks = new Map();

        function makeInput(name) {
            const input = { name };
            Object.defineProperty(input, "link", {
                configurable: true,
                get() {
                    const slot = node.inputs.indexOf(input);
                    const link = slotLinks.get(slot);
                    return link ? link.id : null;
                },
            });
            return input;
        }

        function makeLink(id, initialSlot) {
            let targetSlot = initialSlot;
            const link = { id, target_id: 42 };
            Object.defineProperty(link, "target_slot", {
                configurable: true,
                get() { return targetSlot; },
                set(next) {
                    next = Number(next);
                    const occupant = slotLinks.get(next);
                    if (occupant && occupant !== link) throw new Error("occupied-target");
                    if (slotLinks.get(targetSlot) === link) slotLinks.delete(targetSlot);
                    targetSlot = next;
                    slotLinks.set(targetSlot, link);
                },
            });
            slotLinks.set(initialSlot, link);
            graphLinks.set(id, link);
            return link;
        }

        node = {
            id: 42,
            inputs: [
                makeInput("model"),
                makeInput("width"),
                makeInput("height"),
                makeInput("ref_image_size"),
                makeInput("sampler_name"),
                makeInput("scheduler"),
                makeInput("ref_pack"),
                makeInput("prompt_pack"),
                makeInput("sigmas"),
                makeInput("continue_existing_video"),
                makeInput("ref_audio_1"),
                makeInput("ref_video_1"),
                makeInput("ref_video_fps_1"),
                makeInput("ref_video_audio_1"),
            ],
            graph: { links: graphLinks, setDirtyCanvas() {} },
            getInputLink(slot) { return slotLinks.get(Number(slot)) || null; },
        };

        refLink = makeLink(1001, 6);
        promptLink = makeLink(1002, 7);
        sigmasLink = makeLink(1003, 8);
        continueLink = makeLink(1004, 9);
        audioLink = makeLink(1005, 10);
        videoLink = makeLink(1006, 11);

        firstChanged = normalizeDynamicReferenceInputOrder(node);
        firstOrder = node.inputs.map((input) => input.name);
        finalTargets = {
            ref_pack: refLink.target_slot,
            prompt_pack: promptLink.target_slot,
            sigmas: sigmasLink.target_slot,
            continue_existing_video: continueLink.target_slot,
            ref_audio_1: audioLink.target_slot,
            ref_video_1: videoLink.target_slot,
        };
        targetNames = {};
        for (const [slot, link] of slotLinks.entries()) {
            if (slot >= 0 && slot < node.inputs.length) targetNames[link.id] = node.inputs[slot].name;
        }
        secondChanged = normalizeDynamicReferenceInputOrder(node);
    `, context);

    assert.equal(context.firstChanged, true);
    assert.deepEqual(Array.from(context.firstOrder), [
        "model",
        "width",
        "height",
        "ref_image_size",
        "sampler_name",
        "scheduler",
        "ref_audio_1",
        "ref_video_1",
        "ref_video_fps_1",
        "ref_video_audio_1",
        "ref_pack",
        "prompt_pack",
        "sigmas",
        "continue_existing_video",
    ]);
    assert.deepEqual(
        JSON.parse(JSON.stringify(context.finalTargets)),
        { ref_pack: 10, prompt_pack: 11, sigmas: 12, continue_existing_video: 13, ref_audio_1: 6, ref_video_1: 7 },
    );
    assert.deepEqual(
        JSON.parse(JSON.stringify(context.targetNames)),
        {
            1001: "ref_pack",
            1002: "prompt_pack",
            1003: "sigmas",
            1004: "continue_existing_video",
            1005: "ref_audio_1",
            1006: "ref_video_1",
        },
    );
    assert.equal(context.secondChanged, false);
});


test("native Load Video connection exposes its selected file for the Clip 0 metadata probe", () => {
    const context = makeContext();

    vm.runInContext(`
        sourceNodeForProbe = {
            id: 7,
            comfyClass: "LoadVideo",
            widgets: [{ name: "file", value: "folder/source.mp4" }],
        };
        continueLinkForProbe = {
            id: 9001,
            origin_id: 7,
            origin_slot: 0,
            target_id: 42,
            target_slot: 0,
        };
        targetNodeForProbe = {
            id: 42,
            inputs: [{ name: "continue_existing_video", link: 9001 }],
            graph: {
                links: { 9001: continueLinkForProbe },
                _nodes: [sourceNodeForProbe],
                getNodeById(id) { return String(id) === "7" ? sourceNodeForProbe : null; },
            },
            getInputLink(slot) { return Number(slot) === 0 ? continueLinkForProbe : null; },
        };
        selectionForProbe = continueVideoUpstreamSelection(targetNodeForProbe);
    `, context);

    assert.equal(context.selectionForProbe.supported, true);
    assert.equal(context.selectionForProbe.sourceType, "LoadVideo");
    assert.equal(context.selectionForProbe.file, "folder/source.mp4");
});

test("connecting native Load Video probes metadata immediately for the Clip 0 card", async () => {
    const context = makeContext();
    context.fetch = async () => ({
        ok: true,
        async json() {
            return {
                ok: true,
                video: {
                    id: "b".repeat(64),
                    kind: "video",
                    original_name: "source.mp4",
                    size_bytes: 12345,
                    duration: 4,
                    width: 1280,
                    height: 720,
                    fps: 30,
                    frame_count: 120,
                    has_audio: true,
                    video_codec: "h264",
                    audio_codec: "aac",
                },
            };
        },
    });

    vm.runInContext(`
        render = () => {};
        syncResolutionMirror = () => {};
        syncDomHeight = () => {};
        resetContinueVideoCache = async () => ({ ok: true });
        resetClip0RuntimeState = (node, runtime, source, message) => {
            runtime._resetSource = source;
            runtime._resetMessage = message;
        };

        sourceNodeImmediate = {
            id: 7,
            comfyClass: "LoadVideo",
            widgets: [{ name: "file", value: "source.mp4" }],
        };
        immediateLink = {
            id: 9002,
            origin_id: 7,
            origin_slot: 0,
            target_id: 42,
            target_slot: 0,
        };
        immediateNode = {
            id: 42,
            inputs: [{ name: "continue_existing_video", link: 9002 }],
            graph: {
                links: { 9002: immediateLink },
                _nodes: [sourceNodeImmediate],
                getNodeById(id) { return String(id) === "7" ? sourceNodeImmediate : null; },
                setDirtyCanvas() {},
            },
            getInputLink(slot) { return Number(slot) === 0 ? immediateLink : null; },
        };
        immediateRuntime = {
            state: { continue_existing_video: null, clips: [] },
            continueVideoProbeKey: "",
            continueVideoProbeEpoch: 0,
            continueVideoProbeBusy: false,
            continueVideoPreviewMeta: null,
            statusText: "Ready",
        };
    `, context);

    await vm.runInContext("probeConnectedContinueVideo(immediateNode, immediateRuntime)", context);

    assert.equal(context.immediateRuntime.continueVideoPreviewMeta.width, 1280);
    assert.equal(context.immediateRuntime.continueVideoPreviewMeta.height, 720);
    assert.equal(context.immediateRuntime.continueVideoPreviewMeta.fps, 30);
    assert.equal(context.immediateRuntime._resetSource.original_name, "source.mp4");
    assert.match(context.immediateRuntime._resetMessage, /Clip 0 connected/);
});


test("backend execution descriptor restores Clip 0 independently of clips_json", () => {
    const context = makeContext();
    vm.runInContext(`
        runtimeAfterExecution = {
            state: { continue_existing_video: null, clips: [] },
            continueVideoPreviewMeta: null,
        };
        executionInfo = {
            continue_existing_video: {
                id: "c".repeat(64),
                kind: "video",
                original_name: "executed-source.mp4",
                size_bytes: 4567,
                duration: 8.5,
                width: 1280,
                height: 720,
                fps: 30,
                frame_count: 255,
                has_audio: true,
                video_codec: "h264",
                audio_codec: "aac",
            },
        };
        appliedExecutionSource = applyExecutedContinueVideoDescriptor(runtimeAfterExecution, executionInfo);
    `, context);

    assert.equal(context.appliedExecutionSource.original_name, "executed-source.mp4");
    assert.equal(context.runtimeAfterExecution.state.continue_existing_video.width, 1280);
    assert.equal(context.runtimeAfterExecution.continueVideoPreviewMeta.height, 720);
});
