import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const source = readFileSync(
    process.env.H3_EXTENDER_SOURCE || new URL("../web/extender.js", import.meta.url),
    "utf8",
);

test("FL2VA First/Last slots consume native file drags and reuse uploadClipFrame", () => {
    const start = source.indexOf("function renderFl2vaFrames(node, runtime)");
    const end = source.indexOf("function syncFl2vaHorizontalScroll", start);
    assert.ok(start >= 0 && end > start);
    const body = source.slice(start, end);

    assert.match(body, /for \(const kind of \["first", "last"\]\)/);
    assert.match(body, /slot\.addEventListener\("dragover", \(event\) => \{/);
    assert.match(body, /if \(!hasSystemFileDragPayload\(event\)\) return;[\s\S]*event\.preventDefault\(\);[\s\S]*if \(load\.disabled\) return;/);
    assert.match(body, /event\.preventDefault\(\);[\s\S]*thumb\.style\.borderColor = "rgba\(150,205,255,.95\)";/);
    assert.match(body, /slot\.addEventListener\("drop", async \(event\) => \{/);
    assert.match(body, /slot\.addEventListener\("drop", async \(event\) => \{[\s\S]*if \(!hasSystemFileDragPayload\(event\)\) return;[\s\S]*event\.preventDefault\(\);[\s\S]*if \(load\.disabled\) return;[\s\S]*const file = singleSystemImageFileFromDropEvent\(event\);[\s\S]*await uploadClipFrame\(node, runtime, clipIndex, kind, file\);/);
    assert.equal(body.includes('kind === "guide"'), false);
});

test("FL2VA frame drop keeps the existing Previous-to-manual behavior in uploadClipFrame", () => {
    const start = source.indexOf("async function uploadClipFrame(node, runtime, clipIndex, kind, file");
    const end = source.indexOf("function removeClipFrame", start);
    assert.ok(start >= 0 && end > start);
    const body = source.slice(start, end);

    assert.match(body, /if \(kind === "first" && String\(clip\.first_source \|\| "manual"\) === "previous_clip"\)/);
    assert.match(body, /clip\.first_source = "manual";/);
    assert.match(body, /invalidateFl2vaPlanAndFollowers\(runtime, clipIndex, true\);/);
});
