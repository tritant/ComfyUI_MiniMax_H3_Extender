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

function dropEvent(files, { types = ["Files"], items = null } = {}) {
    return {
        dataTransfer: {
            files,
            types,
            items: items ?? files.map(() => ({ kind: "file" })),
        },
    };
}


test("Firefox dragover recognizes an OS file drag even before files are exposed", () => {
    const context = makeContext();
    context.event = dropEvent([], { types: ["Files"], items: [] });
    assert.equal(vm.runInContext("hasSystemFileDragPayload(event)", context), true);
    assert.equal(vm.runInContext("singleSystemImageFileFromDropEvent(event)", context), null);
});

test("global ref drop accepts exactly one native system image", () => {
    const context = makeContext();
    context.event = dropEvent([{ name: "character.png", type: "image/png" }]);
    const result = vm.runInContext("singleSystemImageFileFromDropEvent(event)", context);
    assert.equal(result.name, "character.png");
});

test("global ref drop accepts an image extension when Windows provides no MIME type", () => {
    const context = makeContext();
    context.event = dropEvent([{ name: "character.webp", type: "" }]);
    const result = vm.runInContext("singleSystemImageFileFromDropEvent(event)", context);
    assert.equal(result.name, "character.webp");
});

test("global ref drop rejects multiple files, non-images and non-file drag payloads", () => {
    const context = makeContext();

    context.event = dropEvent([
        { name: "one.png", type: "image/png" },
        { name: "two.png", type: "image/png" },
    ]);
    assert.equal(vm.runInContext("singleSystemImageFileFromDropEvent(event)", context), null);

    context.event = dropEvent([{ name: "notes.txt", type: "text/plain" }]);
    assert.equal(vm.runInContext("singleSystemImageFileFromDropEvent(event)", context), null);

    context.event = dropEvent(
        [{ name: "character.png", type: "image/png" }],
        { types: ["text/plain"], items: [{ kind: "string" }] },
    );
    assert.equal(vm.runInContext("singleSystemImageFileFromDropEvent(event)", context), null);
});

test("global ref slot drop reuses the existing uploadReference path", () => {
    const start = source.indexOf("function renderReferences(node, runtime)");
    const end = source.indexOf("function fl2vaPreviousFrameUrl", start);
    assert.ok(start >= 0 && end > start);
    const body = source.slice(start, end);
    assert.match(body, /if \(!hasSystemFileDragPayload\(event\)\) return;[\s\S]*event\.preventDefault\(\);[\s\S]*if \(load\.disabled\) return;/);
    assert.match(body, /slot\.addEventListener\("drop", async \(event\) => \{[\s\S]*if \(!hasSystemFileDragPayload\(event\)\) return;[\s\S]*event\.preventDefault\(\);[\s\S]*if \(load\.disabled\) return;[\s\S]*const file = singleSystemImageFileFromDropEvent\(event\);[\s\S]*await uploadReference\(node, runtime, index, file\);/);
    assert.equal(body.includes("uploadLocalPicture("), false);
});
