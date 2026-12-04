import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

const source = readFileSync(new URL("../web/live_preview.js", import.meta.url), "utf8")
    .replace(/^import .*;\r?\n/gm, "");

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
        console, Set, Map, URL, URLSearchParams,
    });
    vm.runInContext(source, context);
    return context;
}

function makeState() {
    const listeners = {};
    const classes = new Set();
    const video = {
        style: {}, currentTime: 12.5, paused: false, duration: 30, src: "corrected",
        played: 0, autoplay: true,
        addEventListener(name, fn) { (listeners[name] ||= []).push(fn); },
        // Like a browser: a new source with the autoplay attribute starts playing.
        load() {
            if (this.autoplay) this.play();
            for (const fn of listeners.loadedmetadata || []) fn();
            listeners.loadedmetadata = [];
        },
        play() { this.played += 1; this.paused = false; return Promise.resolve(); },
        pause() { this.paused = true; },
    };
    return {
        video,
        label: { textContent: "FINAL PREVIEW — 3 clips" },
        autoToneButton: {
            style: {}, textContent: "", title: "",
            classList: { toggle(name, on) { if (on) classes.add(name); else classes.delete(name); }, has: (n) => classes.has(n) },
        },
        currentVideoInfo: { filename: "exact_0.mp4", type: "temp", subfolder: "" },
        colorPreviewBaked: true,
        colorTimeline: [],
        autoToneCompare: null,
    };
}

const corrected = { filename: "exact_0.mp4", type: "temp", subfolder: "" };
const neutral = { filename: "preview_0.mp4", type: "temp", subfolder: "" };
const manual = [{ start: 10, end: 20, adjustment: { contrast: 120, brightness: 100, saturation: 100 } }];

test("button hidden without an uncorrected preview", () => {
    const ctx = makeContext();
    const state = makeState();
    ctx.setAutoToneCompare(state, corrected, null, null);
    assert.equal(state.autoToneButton.style.display, "none");
    assert.equal(state.autoToneCompare, null);
});

test("toggle swaps to the uncorrected preview at the same time and back", () => {
    const ctx = makeContext();
    const state = makeState();
    ctx.setAutoToneCompare(state, corrected, neutral, manual);
    assert.equal(state.autoToneButton.style.display, "");
    assert.equal(state.autoToneButton.textContent, "AUTO TONE: ON");

    ctx.toggleAutoToneCompare(state);
    assert.match(state.video.src, /preview_0\.mp4/);
    assert.equal(state.video.currentTime, 12.5);
    assert.equal(state.video.played, 1);                       // keeps playing
    assert.equal(state.autoToneButton.textContent, "AUTO TONE: OFF");
    assert.ok(state.autoToneButton.classList.has("h3-auto-tone-off"));
    assert.match(state.label.textContent, /AUTO TONE OFF/);
    assert.notEqual(state.video.style.filter, "none");         // manual 🎨 edit at t=12.5
    assert.equal(state.currentVideoInfo.filename, "exact_0.mp4"); // Save stays on corrected

    ctx.toggleAutoToneCompare(state);
    assert.match(state.video.src, /exact_0\.mp4/);
    assert.equal(state.video.currentTime, 12.5);
    assert.equal(state.video.style.filter, "none");            // baked: no CSS on top
    assert.equal(state.label.textContent, "FINAL PREVIEW — 3 clips");
});

test("a new preview resets the compare to the corrected result", () => {
    const ctx = makeContext();
    const state = makeState();
    ctx.setAutoToneCompare(state, corrected, neutral, manual);
    ctx.toggleAutoToneCompare(state);
    ctx.setAutoToneCompare(state, corrected, neutral, []);
    assert.equal(state.autoToneCompare.showNeutral, false);
    assert.equal(state.autoToneButton.textContent, "AUTO TONE: ON");
    assert.doesNotMatch(state.label.textContent, /AUTO TONE OFF/);
});

test("a paused frame stays paused at the same time when switching", () => {
    const ctx = makeContext();
    const state = makeState();
    state.video.paused = true;
    state.video.currentTime = 7.25;
    ctx.setAutoToneCompare(state, corrected, neutral, manual);
    ctx.toggleAutoToneCompare(state);
    assert.equal(state.video.paused, true);
    assert.equal(state.video.played, 0);
    assert.equal(state.video.currentTime, 7.25);
    ctx.toggleAutoToneCompare(state);
    assert.equal(state.video.paused, true);
    assert.equal(state.video.played, 0);
    assert.equal(state.video.currentTime, 7.25);
});
