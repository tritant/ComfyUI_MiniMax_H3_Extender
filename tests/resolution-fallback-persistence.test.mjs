import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

const source = readFileSync(
    process.env.H3_EXTENDER_SOURCE || new URL("../web/extender.js", import.meta.url),
    "utf8",
).replace(/^import .*;\r?\n/gm, "");

function makeContext() {
    let extension;
    const context = vm.createContext({
        app: { registerExtension(value) { extension = value; }, graph: null },
        api: {},
        document: {
            getElementById() { return {}; },
            createElement() {
                return { dataset: {}, style: { setProperty() {} }, append() {}, addEventListener() {} };
            },
        },
        requestAnimationFrame(callback) { callback(); },
        console,
    });
    vm.runInContext(source, context);
    vm.runInContext(`
        render = () => {};
        syncDomHeight = () => {};
        syncDynamicAVReferenceInputs = () => {};
        removeLegacyImageRefInputs = () => false;
        notifyWorkflowChanged = () => {};
        captureNativeWorkflowState = () => true;
    `, context);
    return { context, extension: () => extension };
}

function makeNode(clipsJson, mode = "manual", width = 1344, height = 768) {
    const widgets = [
        { name: "clips_json", value: clipsJson },
        { name: "refs_json", value: JSON.stringify({ version: 2, refs: [] }) },
        { name: "generation_mode", value: "ref2va" },
        { name: "motion_context", value: true },
        { name: "resolution_mode", value: mode },
        { name: "megapixels", value: 0.4 },
        { name: "width", value: width },
        { name: "height", value: height },
    ];
    return {
        id: 61,
        widgets,
        inputs: [],
        properties: { h3_manual_width: 896, h3_manual_height: 576 },
        graph: { change() {}, setDirtyCanvas() {} },
    };
}

function baseStateJson() {
    return JSON.stringify({
        version: 2,
        generation_mode: "ref2va",
        motion_context: true,
        clips: [{ id: "clip_1", prompt: "", seed: 1, seed_mode: "fixed", validated: false }],
    });
}

test("Manual -> Auto without refs persists the 1344x768 fallback in clips_json", () => {
    const { context } = makeContext();
    const node = makeNode(baseStateJson(), "manual", 1344, 768);
    const runtime = {
        state: vm.runInContext(`parseState(${JSON.stringify(baseStateJson())})`, context),
        refsState: { version: 2, refs: Array(9).fill(null) },
        jsonWidget: node.widgets[0],
        manualWidth: 1344,
        manualHeight: 768,
        applyingResolutionMirror: false,
        resolutionMirrorActive: false,
        resolutionCallbacksInstalled: false,
        expectedResolution: null,
        cachedCount: 0,
        validatedCount: 0,
    };
    context.node = node;
    context.runtime = runtime;

    vm.runInContext("wrapResolutionWidgetCallbacks(node, runtime)", context);
    const modeWidget = node.widgets.find((widget) => widget.name === "resolution_mode");
    modeWidget.value = "auto_from_ref";
    modeWidget.callback("auto_from_ref");

    const saved = JSON.parse(node.widgets[0].value);
    assert.deepEqual(saved.manual_resolution, { width: 1344, height: 768 });
    assert.equal(runtime.manualWidth, 1344);
    assert.equal(runtime.manualHeight, 768);
});

test("Auto without refs restores the persisted fallback after a frontend rebuild instead of 896x576", () => {
    const { context } = makeContext();
    const persisted = JSON.stringify({
        ...JSON.parse(baseStateJson()),
        manual_resolution: { width: 1344, height: 768 },
    });
    // Simulate the broken rebuild: native width/height and old node properties
    // temporarily expose the schema/stale 896x576 values.
    const node = makeNode(persisted, "auto_from_ref", 896, 576);
    const state = vm.runInContext(`parseState(${JSON.stringify(persisted)})`, context);
    const runtime = {
        state,
        refsState: { version: 2, refs: Array(9).fill(null) },
        jsonWidget: node.widgets[0],
        refsWidget: node.widgets[1],
        generationModeWidget: node.widgets[2],
        motionContextWidget: node.widgets[3],
        manualWidth: 896,
        manualHeight: 576,
        applyingResolutionMirror: false,
        resolutionMirrorActive: false,
        expectedResolution: { width: 1344, height: 768 },
        cachedCount: 1,
        validatedCount: 0,
        cachedClipIds: new Set(["clip_1"]),
        validatedClipIds: new Set(),
        modeValidationState: {},
        modeValidationOrder: {},
    };
    context.node = node;
    context.runtime = runtime;

    vm.runInContext("hydrateRuntimeFromNativeWidgets(node, runtime, false)", context);

    assert.equal(runtime.manualWidth, 1344);
    assert.equal(runtime.manualHeight, 768);
    assert.equal(node.widgets.find((widget) => widget.name === "width").value, 1344);
    assert.equal(node.widgets.find((widget) => widget.name === "height").value, 768);
});

test("backend completion cannot erase the persisted Auto fallback", () => {
    const { context } = makeContext();
    const currentRaw = JSON.stringify({
        ...JSON.parse(baseStateJson()),
        manual_resolution: { width: 1344, height: 768 },
    });
    const backendRaw = baseStateJson(); // backend payload does not carry UI-only fallback metadata
    const runtime = {
        state: vm.runInContext(`parseState(${JSON.stringify(currentRaw)})`, context),
    };
    context.runtime = runtime;
    context.backendRaw = backendRaw;

    vm.runInContext('mergeActiveStateJson(runtime, backendRaw, "ref2va")', context);

    const manual = runtime.state.manual_resolution;
    assert.equal(manual.width, 1344);
    assert.equal(manual.height, 768);
});

test("linked width/height ignore stale hidden resolution and keep validated cache", () => {
    const { context } = makeContext();
    const node = makeNode(baseStateJson(), "manual", 896, 576);
    node.inputs = [
        { name: "width", link: 101 },
        { name: "height", link: 102 },
    ];
    const state = vm.runInContext(`parseState(${JSON.stringify(baseStateJson())})`, context);
    state.clips[0].validated = true;
    const runtime = {
        state,
        expectedResolution: { width: 1344, height: 768 },
        cachedCount: 1,
        validatedCount: 1,
        computedIndices: new Set([0]),
        computedClipIds: new Set(["clip_1"]),
    };
    context.node = node;
    context.runtime = runtime;

    const invalidated = vm.runInContext("invalidateForResolutionChange(node, runtime)", context);

    assert.equal(invalidated, false);
    assert.equal(runtime.state.clips[0].validated, true);
    assert.equal(runtime.cachedCount, 1);
});

test("unlinked stale resolution still invalidates incompatible validated cache", () => {
    const { context } = makeContext();
    const node = makeNode(baseStateJson(), "manual", 896, 576);
    node.inputs = [
        { name: "width", link: null },
        { name: "height", link: null },
    ];
    const state = vm.runInContext(`parseState(${JSON.stringify(baseStateJson())})`, context);
    state.clips[0].validated = true;
    const runtime = {
        state,
        expectedResolution: { width: 1344, height: 768 },
        cachedCount: 1,
        validatedCount: 1,
        computedIndices: new Set([0]),
        computedClipIds: new Set(["clip_1"]),
        jsonWidget: node.widgets[0],
        modeValidationState: {},
        modeValidationOrder: {},
    };
    context.node = node;
    context.runtime = runtime;

    const invalidated = vm.runInContext("invalidateForResolutionChange(node, runtime)", context);

    assert.equal(invalidated, true);
    assert.equal(runtime.state.clips[0].validated, false);
    assert.equal(runtime.cachedCount, 0);
});

