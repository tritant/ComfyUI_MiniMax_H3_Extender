import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

const source = readFileSync(new URL('../web/live_preview.js', import.meta.url), 'utf8')
  .replace(/^import .*;\r?\n/gm, '');
function setup() {
  let extension;
  const context = vm.createContext({
    app: { registerExtension(ext) { extension = ext; }, graph: null },
    api: { apiURL(v) {return v; }, addEventListener() {} },
    document: {getElementById() {return {};}, createElement() {return {style:{},append() {},addEventListener() {}};},head:{appendChild(){}},body:{appendChild(){}}},
    window:{addEventListener(){}},
    requestAnimationFrame(){},
    fetch: async () => ({ok:false}),
    console, URL, Set, Map,
  });
  vm.runInContext(source,context);
  vm.runInContext('makePlayer = () => ({}); stripFinalDecodeOutputs = () => {}; hideCompatibilityWidget = () => {};',context);
  return { context, extension };
}

test('auto_tone_strength normalizes empty, missing and invalid workflow FLOAT values', () => {
  const {context}=setup();
  for (const raw of ['', '  ', null, undefined, 'bad', Infinity]) {
    context.node = {widgets: [{name:'auto_tone_strength',value:raw}]};
    assert.equal(vm.runInContext('normalizeAutoToneStrength(node)',context),100);
    assert.equal(context.node.widgets[0].value,100);
    assert.equal(typeof context.node.widgets[0].value,'number');
  }
});

test('auto_tone_strength preserves valid settings including zero, converts numeric strings and clamps', () => {
  const {context}=setup();
  for (const [raw, expected] of [[0,0],['0',0],[25,25],['175',175],[200,200],[250,200],[-5,0]]) {
    context.node={widgets:[{name:'auto_tone_strength',value:raw}]};
    assert.equal(vm.runInContext('normalizeAutoToneStrength(node)',context), expected);
    assert.equal(context.node.widgets[0].value,expected);
    assert.equal(typeof context.node.widgets[0].value,'number');
  }
});

test('Final Decode repairs a blank FLOAT restored by legacy configure()', async () => {
  const {extension}=setup();
  const nodeType={prototype:{
    onNodeCreated() {this.widgets = [{name:'auto_tone_strength',value:100}];},
    onConfigure(info) {this.widgets[0].value = info.widgets_values[0];},
  }};
  await extension.beforeRegisterNodeDef(nodeType,{name:'MiniMaxH3MotionContextDiskFinalDecode'});
  const node=Object.create(nodeType.prototype);
  node.onNodeCreated();
  node.onConfigure({widgets_values:['']});
  assert.equal(node.widgets[0].value,100);
  node.onConfigure({widgets_values:[0]});
  assert.equal(node.widgets[0].value,0);
});
