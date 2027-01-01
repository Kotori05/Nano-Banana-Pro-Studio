// @ts-check
import { reactive, watch } from '../vendor/vue.esm-browser.prod.js';
import { api } from './api.js';

const names = ['Google', 'OpenAI'];
const settings = ['model_name', 'image_size', 'aspect_ratio', 'nano_banana_task', 'nano_banana_background',
  'nano_banana_thinking', 'nano_banana_search_images', 'enable_search', 'openai_quality', 'openai_format',
  'openai_compression', 'openai_background', 'openai_n', 'temperature', 'top_p', 'top_k', 'max_output_tokens'];

/** @param {Record<string,any>} state @param {(model?:string)=>string} provider */
export function useServices(state, provider) {
  /** @type {Record<string,any>} */
  const drafts = reactive({});
  const busy = reactive({ action: '' });
  const profile = (/** @type {string} */ name) => state.boot?.services?.[name];
  const custom = (/** @type {string} */ name) => Boolean(profile(name)?.custom);
  const officialUrl = (/** @type {string} */ name) => profile(name)?.official_url ||
    (name === 'Google' ? 'https://generativelanguage.googleapis.com/v1beta' : 'https://api.openai.com/v1');
  function apiName(/** @type {string} */ name) {
    const s = profile(name);
    if (s?.custom) return s.api_name || s.base_url;
    if (name === 'Google' && state.boot?.keys?.vertex && !state.boot.keys.google && !state.googleKey) return 'Google 官方 · Vertex AI';
    return `${name} 官方`;
  }
  const models = (/** @type {string} */ name) => (state.boot?.models || []).filter((/** @type {any} */ m) =>
    provider(m.value) === name && (name !== 'Google' || !state.boot.image_models || state.boot.image_models.includes(m.value)));
  function label(/** @type {string} */ name) {
    const s = profile(name);
    return s?.custom ? `${apiName(name)} · ${s.base_url} · ${s.local_model} → ${s.model}` : `${apiName(name)}服务`;
  }
  function invalidate(/** @type {any} */ d) {
    ++d.version;
    d.token = d.message = '';
    d.expires = 0;
    d.confirm = d.unverified = d.failed = false;
  }
  function hydrate(/** @type {string} */ name) {
    const s = profile(name), d = drafts[name];
    const local = s?.local_model || (name === 'Google' && models(name).some((/** @type {any} */ m) => m.value === 'gemini-nano-banana-3')
      ? 'gemini-nano-banana-3' : models(name)[0]?.value || '');
    Object.assign(d, { protocol: s?.custom ? s.protocol : 'official', base_url: s?.base_url || '', api_key: '', official_key: '',
      local_model: local, api_name: s?.custom ? s.api_name || '' : '', model: s?.model || '', acknowledge: false });
    invalidate(d);
  }
  for (const name of names) {
    drafts[name] = { name, version: 0, file: name === 'Google' ? 'GOOGLE_CLOUD_API_KEY.txt' : 'OPENAI_API_KEY.txt' };
    const d = drafts[name];
    watch(() => d.protocol, protocol => {
      const saved = profile(name);
      const same = saved?.custom && saved.protocol === protocol;
      Object.assign(d, { api_key:'', official_key:'', acknowledge:false,
        api_name:same ? saved.api_name || '' : '', base_url:same ? saved.base_url : '', model:same ? saved.model : '' });
    }, {flush:'sync'});
    watch(() => d.base_url, () => { d.api_key = ''; d.acknowledge = false; }, {flush:'sync'});
    watch(() => [d.base_url, d.api_name, d.protocol, d.api_key, d.official_key, d.model, d.local_model, d.acknowledge], () => invalidate(d), {flush:'sync'});
    watch(() => profile(name), () => {
      hydrate(name);
      if (custom(name)) state[name === 'Google' ? 'googleKey' : 'openaiKey'] = '';
    }, {immediate:true, flush:'sync'});
  }
  watch(() => state.view, (view, old) => {
    if (old === 'services') for (const name of names) {
      Object.assign(drafts[name], {api_key:'', official_key:'', acknowledge:false});
      invalidate(drafts[name]);
    }
  }, {flush:'sync'});
  watch(() => custom(provider()), active => {
    if (active) { state.includeHistory = false; state.request_mode = 'auto'; }
  }, {flush:'sync'});
  function validate(/** @type {any} */ d) {
    if (!models(d.name).some((/** @type {any} */ m) => m.value === d.local_model)) return '请选择本地模型。';
    if (d.protocol === 'official') {
      if (!d.official_key.trim()) return '请单独输入新的官方 API Key。';
      return d.acknowledge ? '' : '请确认官方密钥将以明文 TXT 保存。';
    }
    const raw = d.base_url.trim();
    try {
      const url = new URL(raw);
      const local = /^(localhost|127\.\d+\.\d+\.\d+|\[::1\])$/i.test(url.hostname);
      if ((!local && url.protocol !== 'https:') || /[\s?#@\\]/.test(raw) || !/^https?:\/\/[^/]/i.test(raw)) throw Error();
    } catch { return '请填写 HTTPS 服务根地址，不含账号、查询参数或片段。仅本机地址允许 HTTP。'; }
    if (!['compatible','grsai'].includes(d.protocol)) return '请选择协议。';
    if (!/^[a-zA-Z0-9_][a-zA-Z0-9._:/-]{0,255}$/.test(d.model.trim()) || /\.\.|\/\//.test(d.model)) return '请填写有效的远端模型名。';
    const s = profile(d.name);
    if (!d.api_key.trim() && !(s?.custom && s.has_key && s.base_url.replace(/\/+$/, '') === raw.replace(/\/+$/, ''))) return '请填写该地址的专用 API Key。';
    if (!d.acknowledge) return '请先确认服务地址和数据发送范围。';
    return '';
  }
  function checked(/** @type {any} */ d) { return d.token && d.expires > Math.max(state.nowSec, Date.now()/1000); }
  /** @param {any} d @param {string} action */
  async function run(d, action, sample = false) {
    if (busy.action) return;
    const {name, protocol, local_model, acknowledge} = d;
    const official = protocol === 'official' && action !== 'reset';
    /** @type {Record<string,any>} */
    let body = {};
    if (action !== 'reset') {
      if (action === 'check') invalidate(d);
      const error = validate(d);
      if (error) { d.failed = true; d.message = error; return; }
      body = official ? {api_key:d.official_key.trim(), local_model, acknowledge}
        : {protocol, local_model, acknowledge, api_key:d.api_key.trim(), model:d.model.trim(), base_url:d.base_url.trim()};
      if (!official && d.api_name?.trim()) body.api_name = d.api_name.trim();
      if (action === 'save') {
        if (!checked(d) || (d.unverified && !d.confirm)) { d.failed = true; d.message = '请重新预检测并确认结果。'; return; }
        body.check_token = d.token;
        if (!official) body.confirm_unverified = d.unverified && d.confirm;
      } else if (!official && !sample && local_model === state.params.model_name) {
        body.params = Object.fromEntries(settings.map(k => [k, state.params[k]]).filter(([,v]) => ['string','boolean','number'].includes(typeof v)));
      }
    } else if (!custom(name)) {
      hydrate(name);
      d.message = '已恢复官方默认地址，未改动本地 TXT。';
      return;
    } else if (!window.confirm(`恢复 ${name} 官方默认地址并移除当前第三方配置和密钥？官方 TXT 保留。`)) return;
    const version = d.version;
    busy.action = name + action;
    d.failed = false;
    d.message = action === 'check' ? '本地校验通过，正在只读预检测…' : '正在更新服务…';
    try {
      const endpoint = official ? `official-${action}` : action;
      const result = await api(`/api/services/${name}/${endpoint}`, 'POST', body);
      if (action === 'check') {
        if (d.version !== version) return;
        if (official && (!result.ok || !result.verified || result.requires_confirmation || !result.check_token)) {
          d.failed = true;
          d.message = '官方模型列表未验证通过，请检查密钥与模型权限后重试。';
          return;
        }
        if (result.params_match === false) {
          d.failed = true;
          d.message = String(result.message || '参数不匹配，请调整。');
          if (body.api_key) d.message = d.message.replaceAll(body.api_key, '***');
          return;
        }
        if (!result.ok || !result.check_token) throw Error();
        d.token = result.check_token;
        d.expires = Date.now()/1000 + Number(result.expires_in || 300);
        d.unverified = !result.verified || !!result.requires_confirmation;
        d.message = official ? '官方模型列表验证通过，尚未写入 TXT。' : (d.unverified ? '未能验证。' : '预检测通过。') + (result.message || '');
        if (body.api_key) d.message = d.message.replaceAll(body.api_key, '***');
      } else {
        // Never silently adopt a different tab's changes to the other provider.
        state.boot.services = {...state.boot.services, [name]:result[name]};
        if (official) state.boot.keys = {...state.boot.keys, [name.toLowerCase()]:true};
        state[name === 'Google' ? 'googleKey' : 'openaiKey'] = '';
        d.message = official ? `已切换为官方服务，密钥已明文保存到项目根目录 ${d.file}。`
          : action === 'reset' ? '已恢复官方服务。' : '已保存。使用新服务前请重新保存旧任务组。';
      }
    } catch (error) {
      if (version !== d.version && action === 'check') return;
      invalidate(d);
      d.failed = true;
      d.message = official ? '操作失败，请检查官方密钥、模型权限和项目目录写入权限。' : '操作失败，请检查地址、协议、模型及专用密钥后重新预检测。';
      if (error instanceof Error && 'status' in error && !/[{}\[\]]/.test(error.message)) {
        d.message = body.api_key ? error.message.replaceAll(body.api_key, '***') : error.message;
      }
    } finally { busy.action = ''; }
  }
  function keys(name = '') {
    return {google_key: (!name || name === 'Google') && !custom('Google') ? state.googleKey : '',
      openai_key: (!name || name === 'OpenAI') && !custom('OpenAI') ? state.openaiKey : ''};
  }
  function request(/** @type {string} */ name) { return {...keys(name), service_revision:profile(name)?.revision}; }
  function group() { return state.queueData.groups.find((/** @type {any} */ g) => g.id === state.selectedGroup); }
  function owner(g = group()) { return g?.provider || provider(g?.model || g?.item_details?.[0]?.model); }
  function stale(g = group()) {
    const rev = profile(owner(g))?.revision;
    return !!g && rev != null && (g.service_revision || 'official') !== rev;
  }
  function mismatch(/** @type {string} */ model) {
    const s = profile(provider(model));
    return s?.custom && s.local_model && s.local_model !== model ? `此服务仅绑定 ${s.local_model}，请切换模型或修改服务设置。` : '';
  }
  return { drafts, busy, profile, custom, models, label, apiName, officialUrl, checked, run, keys, request, group, owner, stale, mismatch };
}
