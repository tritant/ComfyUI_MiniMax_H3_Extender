import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

const source = readFileSync(
    process.env.H3_EXTENDER_SOURCE || new URL("../web/extender.js", import.meta.url),
    "utf8",
).replace(/^import .*;\r?\n/gm, "");

// Minimal DOM for the production render() path. It models the three browser
// behaviours the strip fix depends on:
// - replaceChildren() lets layout clamp the scroller back to 0;
// - a smooth scroll lands on the next animation frame;
// - an instant scroll aborts a smooth scroll that is still running.
class FakeElement {
    constructor(tagName, document) {
        this.tagName = String(tagName).toUpperCase();
        this.document = document;
        this.children = [];
        this.dataset = {};
        this.style = { setProperty() {} };
        this.listeners = new Map();
        this.clientWidth = 740;
        this._left = 0;
        this._top = 0;
        this._animation = null;
    }

    append(...children) {
        for (const child of children) {
            if (child && typeof child === "object") child.parentElement = this;
            this.children.push(child);
        }
    }

    appendChild(child) {
        this.append(child);
        return child;
    }

    replaceChildren(...children) {
        this.children = [];
        this._left = 0;
        this._top = 0;
        this.append(...children);
    }

    get scrollWidth() {
        const widths = this.children.map((child) =>
            parseFloat(child?.style?.width || child?.style?.minWidth) || 0);
        const gap = parseFloat(this.style.gap) || 0;
        return widths.reduce((sum, width) => sum + width, 0) + Math.max(0, widths.length - 1) * gap;
    }

    get scrollLeft() { return this._left; }
    set scrollLeft(value) { this.scrollTo({ left: value }); }
    get scrollTop() { return this._top; }
    set scrollTop(value) { this.scrollTo({ top: value }); }

    scrollTo({ left = this._left, top = this._top, behavior = "auto" } = {}) {
        const apply = () => {
            this._left = Math.max(0, Math.min(Number(left) || 0, this.scrollWidth - this.clientWidth));
            this._top = Math.max(0, Number(top) || 0);
        };
        const smooth = behavior === "smooth" || (behavior === "auto" && this.style.scrollBehavior === "smooth");
        if (!smooth) {
            this._animation = null;
            apply();
            return;
        }
        const animation = {};
        this._animation = animation;
        this.document.frames.push(() => {
            if (this._animation !== animation) return;
            this._animation = null;
            apply();
        });
    }

    addEventListener(type, handler) { this.listeners.set(type, handler); }
    querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
    querySelectorAll(selector) {
        const all = this.children.flatMap((child) =>
            child && typeof child === "object" ? [child, ...child.querySelectorAll(selector)] : []);
        return all.filter((child) =>
            selector === "textarea[data-h3-prompt-clip-id]"
                && child.tagName === "TEXTAREA" && child.dataset.h3PromptClipId);
    }
    contains(other) {
        return this === other || this.children.some((child) => child?.contains?.(other));
    }
    closest() { return null; }
    setSelectionRange() {}
    focus() {}
}

function makeFixture(mode = "ref2va", nodes2 = false) {
    const document = {
        frames: [],
        activeElement: null,
        getElementById() { return {}; },
        createElement(tagName) { return new FakeElement(tagName, this); },
        createTextNode(text) {
            const node = new FakeElement("#text", this);
            node.textContent = text;
            return node;
        },
    };
    const context = vm.createContext({
        app: { registerExtension() {}, graph: null },
        api: { apiURL(value) { return value; } },
        LiteGraph: { vueNodesMode: nodes2 },
        document,
        requestAnimationFrame(callback) { document.frames.push(callback); },
        alert() {},
        console,
    });
    vm.runInContext(source, context);
    context.mode = mode;
    vm.runInContext(`
        node = { id: 42, widgets: [], inputs: [], properties: {} };
        runtime = {
            root: document.createElement("div"),
            cards: document.createElement("div"),
            refsRow: document.createElement("div"),
            counter: document.createElement("span"),
            status: document.createElement("span"),
            state: {
                generation_mode: mode,
                motion_context: true,
                clips: Array.from({ length: 20 }, (_, i) => newClip(i)),
            },
            refsState: { refs: [] },
            jsonWidget: { value: "" },
            loraNames: [],
            cachedClipIds: new Set(),
            validatedClipIds: new Set(),
            computedClipIds: new Set(),
            computedIndices: new Set(),
            validatedCount: 0,
            activeClipIndex: -1,
            activePhase: "idle",
        };
        runtime.cards.style.gap = "9px";
        runtime.cards.style.scrollBehavior = "smooth";
        render(node, runtime);
    `, context);
    const flushFrames = () => {
        while (document.frames.length) document.frames.shift()();
    };
    flushFrames();
    return {
        context,
        runtime: context.runtime,
        run: (code) => vm.runInContext(code, context),
        render: () => vm.runInContext("render(node, runtime)", context),
        flushFrames,
    };
}

const maxLeft = (row) => row.scrollWidth - row.clientWidth;

for (const nodes2 of [false, true]) {
    test(`${nodes2 ? "Nodes 2.0" : "Legacy"}: a redraw keeps the clip and reference strips in place`, () => {
        const f = makeFixture("ref2va", nodes2);
        f.run(`runtime.refsState = { refs: Array.from({ length: 9 }, (_, i) => ({ id: "r" + i, original_name: "r" + i })) };`);
        f.render();
        f.runtime.refsRow.clientWidth = 200;
        f.runtime.cards.scrollTo({ left: 4000, top: 12, behavior: "instant" });
        f.runtime.refsRow.scrollTo({ left: 300, behavior: "instant" });

        f.render();

        assert.equal(f.runtime.cards.scrollLeft, 4000);
        assert.equal(f.runtime.cards.scrollTop, 12);
        assert.equal(f.runtime.refsRow.scrollLeft, 300);
        f.flushFrames();
        assert.equal(f.runtime.cards.scrollLeft, 4000, "no animation replays a stale position");
    });
}

test("FL2VA First/Last frames follow the restored clip strip", () => {
    const f = makeFixture("fl2va");
    f.runtime.cards.scrollTo({ left: 4000, behavior: "instant" });

    f.render();

    assert.equal(f.runtime.cards.scrollLeft, 4000);
    assert.equal(f.runtime.refsRow.scrollLeft, 4000);
});

test("a shorter timeline clamps the strip to its new end", () => {
    const f = makeFixture("fl2va");
    f.runtime.cards.scrollTo({ left: 4000, behavior: "instant" });
    f.runtime.state.clips.splice(5);

    f.render();

    assert.equal(f.runtime.cards.scrollLeft, maxLeft(f.runtime.cards));
    assert.equal(f.runtime.refsRow.scrollLeft, maxLeft(f.runtime.cards));
});

test("removing a reference redraws the reference strip without a jump", () => {
    const f = makeFixture("ref2va");
    f.run(`runtime.refsState = { refs: Array.from({ length: 9 }, (_, i) => ({ id: "r" + i, original_name: "r" + i })) };`);
    f.render();
    f.runtime.refsRow.clientWidth = 200;
    f.runtime.refsRow.scrollTo({ left: 300, behavior: "instant" });

    // removeReference() calls renderReferences() directly, outside render().
    f.run(`runtime.refsState.refs[8] = null; renderReferences(node, runtime);`);

    assert.equal(f.runtime.refsRow.scrollLeft, 300);
});

test("a redraw during Add Clip / active-card navigation resumes the animation", () => {
    const f = makeFixture("ref2va");
    f.run("navigateCards(runtime, 3000)");

    // A status/progress redraw arrives before the smooth scroll has landed.
    f.render();
    f.flushFrames();

    assert.equal(f.runtime.cards.scrollLeft, 3000);
    f.render();
    assert.equal(f.runtime.cardsNavigation, null, "a reached destination is forgotten");
});

test("an expired or cancelled destination is not resumed", () => {
    const f = makeFixture("ref2va");
    f.runtime.cards.scrollTo({ left: 1200, behavior: "instant" });
    f.run("navigateCards(runtime, 3000); runtime.cardsNavigation.expires = 0;");
    f.render();
    f.flushFrames();
    assert.equal(f.runtime.cards.scrollLeft, 1200);

    f.run("navigateCards(runtime, 3000); runtime.cardsNavigation = null;");
    f.render();
    f.flushFrames();
    assert.equal(f.runtime.cards.scrollLeft, 1200);
});

test("later user scrolling is never overwritten by deferred layout work", () => {
    const f = makeFixture("ref2va", true);
    f.runtime.cards.scrollTo({ left: 4000, behavior: "instant" });
    f.render();
    f.runtime.cards.scrollTo({ left: 1800, behavior: "instant" });
    f.flushFrames();
    assert.equal(f.runtime.cards.scrollLeft, 1800);
});

for (const [label, code] of [
    ["loading a 20-clip project", `applyProjectPayload(node, runtime, { extender: {
        clips_json: JSON.stringify({ clips: Array.from({ length: 20 }, (_, i) => newClip(i)) }) } })`],
    ["New Project", "resetRuntimeForNewProject(node, runtime)"],
]) {
    test(`${label} opens the timeline at clip 1`, () => {
        const f = makeFixture("ref2va");
        f.runtime.cards.scrollTo({ left: 4000, behavior: "instant" });

        f.run(code);
        f.render();

        assert.equal(f.runtime.cards.scrollLeft, 0);
        assert.equal(f.runtime.resetStripScroll, false);
        f.run("runtime.state.clips = Array.from({ length: 20 }, (_, i) => newClip(i)); render(node, runtime);");
        f.runtime.cards.scrollTo({ left: 2000, behavior: "instant" });
        f.render();
        assert.equal(f.runtime.cards.scrollLeft, 2000, "only the first redraw resets");
    });
}

test("a reset also drops a pending navigation", () => {
    const f = makeFixture("ref2va");
    f.run("navigateCards(runtime, 3000); runtime.resetStripScroll = true;");
    f.render();
    f.flushFrames();
    assert.equal(f.runtime.cards.scrollLeft, 0);
    assert.equal(f.runtime.cardsNavigation, null);
});
