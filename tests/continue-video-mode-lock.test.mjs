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
        setTimeout,
        clearTimeout,
        console,
    });
    vm.runInContext(source, context);
    return context;
}

function makeState(context, mode, motion) {
    return vm.runInContext(`parseState(JSON.stringify({
        version: 2,
        generation_mode: ${JSON.stringify(mode)},
        motion_context: ${JSON.stringify(motion)},
        continue_existing_video: {
            id: "${"a".repeat(64)}", kind: "video", original_name: "source.mp4",
            width: 1280, height: 720, fps: 30, duration: 12, frame_count: 360
        },
        continue_video_resize: { mode: "auto", megapixels: 0.9 },
        mode_clips: {
            ref2va: [{ id: "r1", prompt: "ref", seed: 1, duration: 10, validated: true }],
            fl2va: [{ id: "f1", prompt: "fl", seed: 2, duration: 10, validated: true }]
        },
        clips: ${mode === "fl2va"
            ? '[{ id: "f1", prompt: "fl", seed: 2, duration: 10, validated: true }]'
            : '[{ id: "r1", prompt: "ref", seed: 1, duration: 10, validated: true }]'}
    }))`, context);
}

test("connecting Clip 0 does not force Motion OFF back to Motion ON", () => {
    const context = makeContext();
    context.runtime = {
        state: makeState(context, "ref2va", false),
        continueVideoSocketConnected: false,
    };
    context.node = { inputs: [{ name: "continue_existing_video", link: 123 }] };

    vm.runInContext("refreshContinueVideoSocketState(node, runtime)", context);
    assert.equal(context.runtime.state.generation_mode, "ref2va");
    assert.equal(context.runtime.state.motion_context, false);
});

test("connecting Clip 0 does not force FL2VA to Ref2VA", () => {
    const context = makeContext();
    context.runtime = {
        state: makeState(context, "fl2va", false),
        continueVideoSocketConnected: false,
    };
    context.node = { inputs: [{ name: "continue_existing_video", link: 123 }] };

    vm.runInContext("refreshContinueVideoSocketState(node, runtime)", context);
    assert.equal(context.runtime.state.generation_mode, "fl2va");
    assert.equal(context.runtime.state.motion_context, false);
});

test("Clip 0 mode switch invalidation clears every generated timeline but keeps Clip 0", () => {
    const context = makeContext();
    context.runtime = {
        state: makeState(context, "ref2va", true),
        modeValidationState: {
            ref2va_motion: new Map([["r1", true]]),
            ref2va_independent: new Map([["r1", true]]),
            fl2va: new Map([["f1", true]]),
        },
        modeValidationOrder: { ref2va_motion: ["r1"], fl2va: ["f1"] },
        cachedClipIds: new Set(["r1", "f1"]),
        validatedClipIds: new Set(["r1", "f1"]),
        computedIndices: new Set([0]),
        computedClipIds: new Set(["r1"]),
        cachedCount: 2,
        validatedCount: 2,
        checkpointActive: true,
        checkpointInterrupted: true,
        checkpointSnapshotCount: 2,
        cacheStateRestored: true,
    };
    const sourceId = context.runtime.state.continue_existing_video.id;
    const resizeMode = context.runtime.state.continue_video_resize.mode;

    vm.runInContext("invalidateAllGeneratedStateForContinueModeSwitch(runtime)", context);

    assert.equal(context.runtime.state.mode_clips.ref2va[0].validated, false);
    assert.equal(context.runtime.state.mode_clips.fl2va[0].validated, false);
    assert.equal(context.runtime.state.continue_existing_video.id, sourceId);
    assert.equal(context.runtime.state.continue_video_resize.mode, resizeMode);
    assert.equal(context.runtime.cachedClipIds.size, 0);
    assert.equal(context.runtime.validatedClipIds.size, 0);
    assert.equal(context.runtime.computedClipIds.size, 0);
    assert.equal(context.runtime.cachedCount, 0);
    assert.equal(context.runtime.validatedCount, 0);
    assert.equal(context.runtime.checkpointActive, false);
    assert.equal(context.runtime.checkpointInterrupted, false);
    assert.equal(Object.keys(context.runtime.modeValidationState).length, 0);
});

test("Clip 0 mode changes use the all-mode cache invalidation endpoint", () => {
    assert.match(source, /\/h3_extender\/continue_video\/invalidate_modes/);
    assert.match(source, /invalidateContinueVideoModeCaches\([\s\S]*next/);
    assert.match(source, /invalidateContinueVideoModeCaches\([\s\S]*nextMotionContext/);
    assert.doesNotMatch(source, /Disconnect continue_existing_video before switching generation mode\./);
    assert.doesNotMatch(source, /ensureContinueVideoCompatibleModeState/);
});
