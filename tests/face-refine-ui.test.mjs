import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';
const source=readFileSync(new URL('../web/live_preview.js',import.meta.url),'utf8').replace(/^import .*;\r?\n/gm,'');
class Element {
    constructor(tag) {this.tagName=tag.toUpperCase(); this.style={setProperty(k,v){this[k]=v;}};this.children=[];this.handlers={};this.isConnected=false;this.value='';}
    append(...items){this.children.push(...items);}
    appendChild(item){this.append(item);return item;}
    addEventListener(name,fn){this.handlers[name]=fn;}
    fire(name){this.handlers[name]?.();}
}
function setup(mode="legacy",opened=false,all=false){
    const ctx=vm.createContext({app:{registerExtension(){}},api:{},URLSearchParams,console,document:{createElement:t=>new Element(t),getElementById:()=>({})},requestAnimationFrame(){},LiteGraph:{vueNodesMode:mode==="nodes2"}});
    vm.runInContext(source,ctx);
    const on={name:'face_refine_enabled',value:false,type:'toggle'}, settings={name:'face_refine_settings',value:'{}',type:'text'};
    const native=all?Object.entries({filename_prefix:"MiniMax_H3_cached",output_directory:"",codec:"H.264",crf:17,preset:"fast",audio_bitrate:"192k",autoplay:true,auto_save_project:false,save_individual_clips:false,relayvsr_x2:false,relayvsr_detail:50}).map(([name,value])=>({name,value,type:typeof value})):[];
    const node={widgets:[...native,on,settings],properties:{h3_face_refine_open:opened},size:[400,opened?1035:600],graph:{setDirtyCanvas(){},change(){}},setSize(size){this.size=Array.from(size);},addDOMWidget(name,type,box,opts){const widget={name,type,box,opts,last_y:300};this.widgets.push(widget);this.panel=widget;return widget;}};
    ctx.node=node; vm.runInContext('makePlayer(node)',ctx);
    node.panel.box.isConnected=true;
    node.panel.box.closest=()=>mode==='nodes2'?{}:null;
    vm.runInContext('syncPlayerToNode(node,node.__h3LivePreview,true)',ctx);
    const face=node.__h3FaceRefine.box;
    return {ctx,node,on,settings,face,header:face.children[0],content:face.children[1]};
}
test('FaceRefine defaults OFF and collapsed, toggle does not expand, hidden values serialize',()=>{
    const {node,on,settings,header,content}=setup();
    assert.equal(content.style.display,'none'); assert.equal(header.children[1].textContent,'OFF');
    assert.equal(node.panel.opts.serialize,false); assert.equal(on.serializeValue(),false);
    header.children[1].fire('click'); assert.equal(on.value,true); assert.equal(content.style.display,'none');
    assert.equal(settings.serializeValue(),'{}'); assert.equal(node.__h3FaceRefine.height(),34); assert.equal(node.panel.opts.getMinHeight(),267);
});
test('Foldout settings change JSON, restore on load, reset defaults, never duplicate panel',()=>{
    const {ctx,node,settings,header,content}=setup();
    header.children[0].fire('click');assert.equal(content.style.display,'block');assert.equal(node.properties.h3_face_refine_open,true);
    const denoise=content.children.find(row=>row.children[0]?.textContent==='denoise').children[1];
    denoise.value='0.3';denoise.fire('change');assert.equal(JSON.parse(settings.value).denoise,.3);
    settings.value='{"max_face_height":250,"atlas_size":896,"faces_per_atlas":4}';node.__h3FaceRefine.refresh();
    const maxHeight=content.children.find(row=>row.children[0]?.textContent==='max_face_height').children[1];
    assert.equal(maxHeight.value,'250');assert.equal(denoise.value,'0.25');
    const crop=content.children.find(row=>row.children[0]?.textContent==='crop_factor').children[1];
    assert.equal(crop.value,'2.2');
    crop.value='2.35';crop.fire('change');assert.equal(JSON.parse(settings.value).crop_factor,2.35);
    assert.ok(!content.children.some(row=>['atlas_size','faces_per_atlas'].includes(row.children[0]?.textContent)));
    denoise.value='0.3';denoise.fire('change');assert.ok(!('atlas_size' in JSON.parse(settings.value)));assert.ok(!('faces_per_atlas' in JSON.parse(settings.value)));
    const panel=node.panel;vm.runInContext('makePlayer(node)',ctx);assert.equal(node.panel,panel);assert.equal(node.widgets.length,3);
    content.children.at(-1).fire('click');assert.equal(JSON.parse(settings.value).max_faces,10);assert.equal(JSON.parse(settings.value).crop_factor,2.2);assert.equal(JSON.parse(settings.value).confidence,.2);assert.ok(!('atlas_size' in JSON.parse(settings.value)));assert.ok(!('faces_per_atlas' in JSON.parse(settings.value)));
    header.children[0].fire('click');assert.equal(content.style.display,'none');assert.equal(node.properties.h3_face_refine_open,false);
});
test('Project save/load includes settings and refreshes panel; old projects are OFF',()=>{
    const extender=readFileSync(new URL('../web/extender.js',import.meta.url),'utf8');
    assert.match(extender,/"face_refine_enabled",\s*"face_refine_settings",/);
    assert.ok(extender.includes('setWidgetValue(finalNode, "face_refine_enabled", false)'));
    assert.ok(extender.includes('finalNode.__h3FaceRefine?.refresh()'));
    assert.ok(source.includes('params.set("face_refine_enabled"'));
});

for (const mode of ['legacy','nodes2']) {
    test(`FaceRefine ${mode}: fixed foldout shares the preview widget and releases all extra height`,()=>{
        const {ctx,node,face,header}=setup(mode);
        const state=node.__h3LivePreview;
        const sync=()=>vm.runInContext('syncPlayerToNode(node,node.__h3LivePreview,true)',ctx);
        const original=node.size[1],videoHeight=state.video.style.height;
        assert.equal(state.box.children[0],face);
        assert.equal(state.box.children[1],state.header);
        assert.equal(state.box.children[2],state.video);
        assert.equal(face.style.height,'34px');assert.equal(face.style.maxHeight,'34px');assert.equal(face.style.flex,'0 0 34px');
        for(let i=0;i<3;i++) {
            header.children[0].fire('click');sync();
            assert.equal(face.style.height,'469px');assert.equal(node.panel.opts.getMinHeight(),702);
            if(mode==='legacy') {assert.equal(node.size[1],original+435);assert.equal(state.video.style.height,videoHeight);}
            header.children[0].fire('click');sync();
            assert.equal(face.style.height,'34px');assert.equal(face.style.maxHeight,'34px');assert.equal(node.panel.opts.getMinHeight(),267);
            assert.equal(state.box.style['--comfy-widget-min-height'],'267px');
            assert.equal(node.size[1],original);assert.equal(state.video.style.height,videoHeight);
        }
        assert.equal(node.widgets.length,3);
    });
    test(`FaceRefine ${mode}: restored expanded state can collapse without leaving its old minimum`,()=>{
        const {ctx,node,face,header}=setup(mode,true);
        assert.equal(face.style.height,'469px');assert.equal(node.panel.opts.getMinHeight(),702);
        header.children[0].fire('click');vm.runInContext('syncPlayerToNode(node,node.__h3LivePreview,true)',ctx);
        assert.equal(face.style.height,'34px');assert.equal(node.panel.opts.getMinHeight(),267);
        if(mode==='legacy') assert.equal(node.size[1],600);
    });
}

for (const mode of ['legacy','nodes2']) {
    test(`FaceRefine ${mode}: all 15 settings have descriptive native hover tooltips`,()=>{
        const {ctx,node,settings,header,content}=setup(mode);
        header.children[0].fire('click');
        const keys=vm.runInContext('FACE_FIELDS.map(([key])=>key)',ctx);
        assert.equal(keys.length,15);
        for (const key of keys) {
            const row=content.children.find(row=>row.children[0]?.textContent===key);
            assert.ok(row, key);
            assert.equal(typeof row.title,'string',key);
            assert.ok(row.title.length>35,key);
            assert.equal(row.children[0].title,row.title,key);
            assert.equal(row.children[1].title,row.title,key);
        }
        assert.equal(new Set(content.children.slice(0,15).map(row=>row.title)).size,15);
        assert.match(header.children[0].title,/collapse/);
        assert.match(header.children[1].title,/RelayVSR/);
        assert.match(content.children.at(-1).title,/defaults/);
        assert.equal(settings.value,'{}');
        assert.equal(node.__h3FaceRefine.height(),469);
        header.children[0].fire('click');
        assert.equal(node.__h3FaceRefine.height(),34);
    });
}

for(const mode of ['legacy','nodes2']) {
    test(`Unified ${mode}: three fixed sections independently fold and retain preview height`,()=>{
        const {ctx,node}=setup(mode,false,true);
        const state=node.__h3LivePreview,g=node.__h3GlobalSettings,f=node.__h3FaceRefine,r=node.__h3RelaySettings;
        assert.deepEqual(state.box.children.slice(0,3),[g.box,f.box,r.box]);
        assert.equal(g.box.children[0].children.length,1);
        assert.equal(g.height(),265);assert.equal(r.height(),34);
        const sync=()=>vm.runInContext('syncPlayerToNode(node,node.__h3LivePreview,true)',ctx);
        const click=section=>{section.box.children[0].children[0].fire('click');sync();};
        const initial=node.size[1], min=node.panel.opts.getMinHeight();
        click(g);assert.equal(g.height(),34);assert.equal(node.panel.opts.getMinHeight(),min-231);
        click(r);assert.equal(r.height(),65);click(f);assert.equal(f.height(),469);
        click(r);click(f);assert.equal(node.panel.opts.getMinHeight(),347);
        click(g);assert.equal(node.panel.opts.getMinHeight(),min);
        if(mode==='legacy')assert.equal(node.size[1],initial);
        assert.equal(node.widgets.length,14);
    });
    test(`Unified ${mode}: native values serialize in place and refresh after project load`,()=>{
        const {ctx,node}=setup(mode,false,true);
        const g=node.__h3GlobalSettings,r=node.__h3RelaySettings;
        const original=node.widgets.slice();
        const widget=key=>node.widgets.find(w=>w.name===key);
        const input=(section,key)=>section.box.children[1].children.find(row=>row.children[0].textContent===key).children[1];
        assert.equal(r.box.children[0].children[1].textContent,'OFF');
        r.box.children[0].children[1].fire('click');assert.equal(widget('relayvsr_x2').serializeValue(),true);assert.equal(r.height(),34);
        input(g,'crf').value='99';input(g,'crf').fire('change');assert.equal(widget('crf').serializeValue(),51);
        input(g,'codec').value='FFV1 lossless';input(g,'codec').fire('change');assert.equal(widget('codec').serializeValue(),'FFV1 lossless');
        input(g,'output_directory').value='test/sub';input(g,'output_directory').fire('change');assert.equal(widget('output_directory').serializeValue(),'test/sub');
        input(g,'autoplay').checked=false;input(g,'autoplay').fire('change');assert.equal(widget('autoplay').serializeValue(),false);
        widget('relayvsr_detail').value=73;widget('relayvsr_x2').value=false;widget('crf').value=16;
        vm.runInContext('makePlayer(node)',ctx);
        assert.equal(input(r,'relayvsr_detail').value,'73');assert.equal(input(g,'crf').value,'16');assert.equal(r.box.children[0].children[1].textContent,'OFF');
        assert.deepEqual(node.widgets,original);
        for(const w of node.widgets.slice(0,-1)){assert.equal(w.hidden,true);assert.equal(w.serializeValue(),w.value);}
        for(const section of [g,r])for(const row of section.box.children[1].children)assert.ok(row.title.length>15);
    });
}

test('Debug checkbox alone selects temporary annotated preview, OFF returns to normal',()=>{
    const {ctx,node,settings,header,content}=setup();
    const state=node.__h3LivePreview;
    assert.equal(state.header.children.length,3);
    assert.equal(state.debugButton,undefined);
    header.children[0].fire('click');
    const input=content.children.find(row=>row.children[0]?.textContent==='debug_face_boxes').children[1];
    assert.equal(input.checked,false);
    state.originalVideoInfo={filename:'normal.mp4',type:'output'};
    state.relayVideoInfo={filename:'upscale.mp4',type:'temp'};
    state.debugVideoInfo={filename:'debug.mp4',type:'temp'};
    state.video.load=()=>{};state.video.currentTime=2;state.video.paused=true;
    ctx.api.apiURL=x=>x;
    vm.runInContext('applyPreviewVariant(node,node.__h3LivePreview,"upscale")',ctx);
    input.checked=true;input.fire('change');assert.equal(JSON.parse(settings.value).debug_face_boxes,true);
    assert.equal(state.previewVariant,'debug');assert.equal(state.currentVideoInfo.filename,'debug.mp4');
    assert.equal(state.saveButton.disabled,true);assert.equal(state.relayButton.style.display,'none');
    state.relayButton.fire('click');assert.equal(state.currentVideoInfo.filename,'debug.mp4');
    input.checked=false;input.fire('change');assert.equal(JSON.parse(settings.value).debug_face_boxes,false);
    assert.equal(state.previewVariant,'upscale');assert.equal(state.currentVideoInfo.filename,'upscale.mp4');
    assert.equal(state.saveButton.disabled,false);assert.equal(state.relayButton.style.display,'inline-block');
    state.relayButton.fire('click');assert.equal(state.currentVideoInfo.filename,'normal.mp4');
    input.checked=true;input.fire('change');assert.equal(state.previewVariant,'debug');
    content.children.at(-1).fire('click');assert.equal(state.previewVariant,'original');
});
