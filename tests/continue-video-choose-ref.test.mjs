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
        URLSearchParams,
        console,
    });
    vm.runInContext(source, context);
    return context;
}

test("Clip 0 Choose Ref keeps canonical global Picture slots and skips local reservations", () => {
    const context = makeContext();
    context.runtime = {
        refsState: { refs: [
            { id: "a".repeat(64), original_name: "face.png" },
            null, null, null, null, null, null, null, null,
        ] },
        state: {
            clips: [{ local_refs: { version: 1, images: [{ slot: 2, ref: { id: "b".repeat(64) } }], videos: [], audios: [] } }],
        },
    };
    const result = vm.runInContext("clip0ReferenceTargetSlots(runtime).map(x => ({index:x.index, hasRef:Boolean(x.ref)}))", context);
    assert.equal(result.some((x) => x.index === 1), false); // Picture 2 stays reserved locally.
    assert.equal(result[0].index, 0);                      // Picture 1 stays Picture 1.
    assert.equal(result[0].hasRef, true);                  // Existing Picture 1 can be explicitly replaced.
    assert.equal(result.some((x) => x.index === 2), true); // Picture 3 remains Picture 3; no compaction.
});

test("Clip 0 frame picker uses the dedicated streamed source endpoint", () => {
    const context = makeContext();
    context.node = {
        inputs: [{ name: "continue_existing_video", link: 7 }],
        graph: {
            links: { 7: { origin_id: 42, target_slot: 0 } },
            getNodeById(id) {
                if (id !== 42) return null;
                return { id: 42, comfyClass: "LoadVideo", widgets: [{ name: "file", value: "folder/source.mp4" }] };
            },
            _nodes: [],
        },
    };
    context.runtime = { state: {} };
    const url = vm.runInContext("continueVideoFramePickerUrl(node, runtime)", context);
    assert.match(url, /^\/h3_extender\/continue_video\/source\?/);
    assert.match(url, /file=folder%2Fsource\.mp4/);
});

test("Choose Ref is a normal Ref/Picture upload, not a new reference namespace", () => {
    assert.match(source, /await uploadReference\(node, runtime, slotIndex, file\)/);
    assert.match(source, /<Picture \$\{slotIndex \+ 1\}>/);
    assert.doesNotMatch(source, /clip0_picture_/);
});
