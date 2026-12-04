import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

const source = readFileSync(
    process.env.H3_LIVE_PREVIEW_SOURCE || new URL("../web/live_preview.js", import.meta.url),
    "utf8",
).replace(/^import .*;\r?\n/gm, "");

function makeContext() {
    const context = vm.createContext({
        app: { registerExtension() {}, graph: null },
        api: { apiURL(value) { return value; }, addEventListener() {} },
        document: {
            getElementById() { return {}; },
            createElement() { return { style: {}, append() {}, addEventListener() {} }; },
            head: { appendChild() {} },
            body: { appendChild() {} },
        },
        window: { addEventListener() {} },
        requestAnimationFrame() {},
        fetch: async () => ({ ok: false }),
        alert() {},
        console,
        Set,
        Map,
        URL,
    });
    vm.runInContext(source, context);
    return context;
}

function makeNode(outputs) {
    return {
        outputs: outputs.map((output) => ({ ...output, links: output.links ? [...output.links] : null })),
        graph: { setDirtyCanvas() {} },
        removeOutput(index) { this.outputs.splice(index, 1); },
        addOutput(name, type) { this.outputs.push({ name, type, links: null }); },
    };
}

test("Final Decode preserves video and editor_batch while stripping historical outputs", () => {
    const context = makeContext();
    context.node = makeNode([
        { name: "video", type: "VIDEO", links: [11] },
        { name: "editor_batch", type: "VIDEO_EDITOR_BATCH", links: [12] },
        { name: "frames", type: "IMAGE", links: null },
        { name: "audio", type: "AUDIO", links: null },
    ]);

    vm.runInContext("stripFinalDecodeOutputs(node)", context);

    assert.deepEqual(
        context.node.outputs.map((output) => [output.name, output.type, output.links]),
        [
            ["video", "VIDEO", [11]],
            ["editor_batch", "VIDEO_EDITOR_BATCH", [12]],
        ],
    );
});

test("Final Decode recreates a missing editor_batch socket after legacy workflow restore", () => {
    const context = makeContext();
    context.node = makeNode([
        { name: "video", type: "VIDEO", links: null },
        { name: "legacy", type: "STRING", links: null },
    ]);

    vm.runInContext("stripFinalDecodeOutputs(node)", context);

    assert.deepEqual(
        context.node.outputs.map((output) => [output.name, output.type]),
        [
            ["video", "VIDEO"],
            ["editor_batch", "VIDEO_EDITOR_BATCH"],
        ],
    );
});
