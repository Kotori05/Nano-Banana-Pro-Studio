import {test} from 'node:test';
import assert from 'node:assert/strict';
import {useStudio} from '../web/js/useStudio.js';
import {nextTick} from '../web/vendor/vue.esm-browser.prod.js';

test('all three forms follow model, tier and old ratio keys without sharing selections',async()=>{
  const old=globalThis.setTimeout;
  globalThis.setTimeout=()=>1;
  try {
    const {state,aspectLabel,autoPixels,aspectChoices,queueAspectChoices,taskAspectChoices}=useStudio();
    const banana='gemini-nano-banana-3',gpt='gpt-image-2';
    state.boot={aspects:['16:9 横版风景','21:9 超宽银幕','1:8 超长竖图'],image_models:[banana],dimensions:{
      [banana]:{'1K':{'21:9':'1493x640'},'2K':{'21:9':'3061x1312'}},
      [gpt]:{'1K':{'21:9':'1344x576'},'2K':{'21:9':'2688x1152'}}}};
    for(const [form,choices] of [[state.params,aspectChoices],[state.queueForm,queueAspectChoices],[state.taskForm,taskAspectChoices]]){
      const field=form===state.params?'model_name':'model';
      Object.assign(form,{[field]:banana,image_size:'1K',aspect_ratio:'21:9 超宽银幕 6336x2688'});
      await nextTick();
      assert.equal(form.aspect_ratio,'21:9 超宽银幕');
      assert.match(aspectLabel(form,form.aspect_ratio),/1493×640/);
      form.image_size='2K';await nextTick();assert.match(aspectLabel(form,form.aspect_ratio),/3061×1312/);
      form[field]=gpt;await nextTick();assert.match(aspectLabel(form,form.aspect_ratio),/2688×1152/);
      assert.ok(!choices().some(a=>a.startsWith('1:8')) && choices().includes('auto'));
      form.aspect_ratio='auto';await nextTick();assert.ok(autoPixels(form));
    }
  } finally {globalThis.setTimeout=old;}
});
