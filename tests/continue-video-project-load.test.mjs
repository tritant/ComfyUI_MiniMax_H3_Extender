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

const clip0 = {
    id: "b".repeat(64), kind: "video", original_name: "project-source.mp4",
    width: 1280, height: 720, fps: 30, duration: 12, frame_count: 360,
};

test("loaded portable project exposes its embedded Clip 0 descriptor", () => {
    const context = makeContext();
    context.project = {
        extender: {
            clips_json: JSON.stringify({
                version: 2,
                generation_mode: "ref2va",
                motion_context: true,
                continue_existing_video: clip0,
                clips: [{ id: "c1", prompt: "", seed: 1, duration: 10, validated: true }],
            }),
        },
    };
    const desc = vm.runInContext("projectContinueVideoDescriptor(project)", context);
    assert.equal(desc.id, clip0.id);
    assert.equal(desc.original_name, "project-source.mp4");
});

test("project load detaches an old continue VIDEO cable without clearing restored Clip 0", () => {
    const context = makeContext();
    const input = { name: "continue_existing_video", link: 77 };
    context.node = {
        inputs: [input],
        disconnectInput(slot) {
            assert.equal(slot, 0);
            this.inputs[slot].link = null;
        },
    };
    context.runtime = {
        state: { continue_existing_video: clip0, clips: [] },
        continueVideoSocketConnected: true,
        continueVideoProbeEpoch: 0,
        continueVideoProbeBusy: true,
        continueVideoProbeKey: "old",
    };
    vm.runInContext(`
        __clearCalls = 0;
        clearContinueVideoAfterDisconnect = async () => { __clearCalls += 1; };
    `, context);

    const detached = vm.runInContext("disconnectContinueVideoForProjectLoad(node, runtime)", context);
    assert.equal(detached, true);
    assert.equal(input.link, null);
    assert.equal(context.runtime.continueVideoSocketConnected, false);

    vm.runInContext("refreshContinueVideoSocketState(node, runtime)", context);
    assert.equal(vm.runInContext("__clearCalls", context), 0);
    assert.equal(context.runtime.state.continue_existing_video.id, clip0.id);
});

test("Load Project applies Clip 0 cable detachment only for projects that embed Clip 0", () => {
    assert.match(
        source,
        /const loadedProjectClip0 = projectContinueVideoDescriptor\(payload\.project \|\| \{\}\);[\s\S]*Boolean\(loadedProjectClip0\)[\s\S]*disconnectContinueVideoForProjectLoad\(node, runtime\);[\s\S]*applyProjectPayload\(node, runtime, payload\.project \|\| \{\}\);/,
    );
});
