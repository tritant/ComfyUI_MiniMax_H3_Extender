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
    vm.runInContext(`
        notifyWorkflowChanged = () => {};
        captureNativeWorkflowState = () => {};
    `, context);
    return context;
}

test("Refine Settings open state persists in frontend node properties only", () => {
    const context = makeContext();
    const node = { properties: {} };
    const runtime = { refineSettingsOpen: false, jsonWidget: { value: "unchanged" } };
    context.node = node;
    context.runtime = runtime;

    vm.runInContext("persistRefineSettingsOpen(node, runtime, true)", context);

    assert.equal(node.properties.h3_refine_settings_open, true);
    assert.equal(runtime.refineSettingsOpen, true);
    assert.equal(runtime.jsonWidget.value, "unchanged");
    assert.equal(vm.runInContext("refineSettingsOpenFromNode(node)", context), true);
});

test("Refine Settings UI is visually promoted and restored from persisted state", () => {
    assert.ok(source.includes('refineSummary.textContent = "⚙  REFINE SETTINGS"'));
    assert.ok(source.includes('const initialRefineSettingsOpen = refineSettingsOpenFromNode(node);'));
    assert.ok(source.includes('refinePanel.open = initialRefineSettingsOpen;'));
    assert.ok(source.includes('refineSettingsOpen: initialRefineSettingsOpen'));
    assert.ok(source.includes('persistRefineSettingsOpen(node, runtime, refinePanel.open);'));
    assert.ok(source.includes('runtime.refineSettingsOpen = refineSettingsOpenFromNode(node);'));
});

test("REFINE ON/OFF does not force the settings panel open", () => {
    assert.ok(!source.includes('refinePanel.open = true;'));
    assert.ok(!source.includes('persistRefineSettingsOpen(node, runtime, true);'));
});


test("Refine Settings shows backend-matched final video size and defaults to 4 steps", () => {
    assert.match(source, /function refinedResolutionFromBase\(width, height, scale\)/);
    assert.match(source, /Final video: \$\{target\.width\} × \$\{target\.height\}/);
    assert.match(source, /refineStepsWidget = getWidget\(node, "refine_steps"\) \|\| \{ name: "refine_steps", value: 4 \}/);
});


test("refining is treated as an active generation phase and refine controls are locked", () => {
    const context = makeContext();
    context.runtime = { activePhase: "refining" };
    assert.equal(vm.runInContext("projectBusy(runtime)", context), true);
    context.runtime.activePhase = "idle";
    assert.equal(vm.runInContext("projectBusy(runtime)", context), false);
    assert.ok(!source.includes('["preparing", "sampling", "complete"]'));
    assert.ok(source.includes('["preparing", "sampling", "refining", "complete"]'));
    assert.ok(source.includes("runtime.refineButton.disabled = refineUiBusy;"));
    assert.ok(source.includes("runtime.refineScaleInput.disabled = refineUiBusy;"));
    assert.ok(source.includes("runtime.refineStepsInput.disabled = refineUiBusy;"));
    assert.ok(source.includes("runtime.refineDenoiseInput.disabled = refineUiBusy;"));
});
