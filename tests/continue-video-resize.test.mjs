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
        api: {},
        document: {
            getElementById() { return {}; },
            createElement() { return { dataset: {}, style: { setProperty() {} }, append() {}, addEventListener() {} }; },
        },
        requestAnimationFrame() {},
        console,
    });
    vm.runInContext(source, context);
    return context;
}

test("Clip 0 resize settings survive clips_json parse/serialize roundtrip", () => {
    const context = makeContext();
    context.raw = JSON.stringify({
        version: 2,
        generation_mode: "ref2va",
        motion_context: true,
        continue_video_resize: { mode: "auto", megapixels: 0.9, width: 1344, height: 768 },
        clips: [{ id: "clip_1", prompt: "", seed: 1, duration: 10, validated: false }],
    });
    const roundtrip = vm.runInContext("serializeState(parseState(raw))", context);
    const payload = JSON.parse(roundtrip);
    assert.deepEqual(payload.continue_video_resize, {
        mode: "auto", megapixels: 0.9, width: 1344, height: 768,
    });
});

test("Clip 0 working geometry supports Original, Auto / MP and Manual independently of source size", () => {
    const context = makeContext();
    context.sourceVideo = {
        id: "a".repeat(64), kind: "video", original_name: "source.mp4",
        width: 1920, height: 1080, fps: 30, duration: 5,
    };
    context.runtime = { state: { continue_video_resize: { mode: "original", megapixels: 0.9, width: 1280, height: 720 } } };

    let resolved = vm.runInContext("continueVideoWorkingResolution(runtime, sourceVideo)", context);
    assert.equal(resolved.mode, "original");
    assert.equal(resolved.compatible, false);

    context.runtime.state.continue_video_resize.mode = "auto";
    resolved = vm.runInContext("continueVideoWorkingResolution(runtime, sourceVideo)", context);
    assert.equal(resolved.mode, "auto");
    assert.equal(resolved.compatible, true);
    assert.equal(resolved.width % 32, 0);
    assert.equal(resolved.height % 32, 0);

    context.runtime.state.continue_video_resize = { mode: "manual", megapixels: 0.9, width: 1280, height: 720 };
    resolved = vm.runInContext("continueVideoWorkingResolution(runtime, sourceVideo)", context);
    assert.deepEqual({ width: resolved.width, height: resolved.height }, { width: 1280, height: 704 });
});

test("workflows without Clip 0 do not gain resize state just by being parsed/serialized", () => {
    const context = makeContext();
    context.raw = JSON.stringify({
        version: 2,
        generation_mode: "ref2va",
        motion_context: true,
        clips: [{ id: "clip_1", prompt: "", seed: 1, duration: 10, validated: false }],
    });
    const payload = JSON.parse(vm.runInContext("serializeState(parseState(raw))", context));
    assert.equal(Object.prototype.hasOwnProperty.call(payload, "continue_video_resize"), false);
});
