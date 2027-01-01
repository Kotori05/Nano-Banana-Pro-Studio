// @ts-check
import { nextTick, reactive, watch } from "../vendor/vue.esm-browser.prod.js";
import { api, assetUrl, plainLedger, uploadFiles } from "./api.js";
import { useServices } from './services.js';

const NEW_VIEWS = ["主页面", "PNG 参数读取", "智能队列", "后台 / 批量 / 计费", "GIF 工具", "PNG 无损优化"];
const VIEW_KEYS = new Set(["chat", "png", "queue", "tasks", "gif", "optimizer"]);

/** @returns {Record<string, any>} */
export function useStudio() {
  /** @type {Record<string, any>} */
  const state = reactive({
    views: NEW_VIEWS,
    view: "chat", boot: null, params: {}, googleKey: "", openaiKey: "",
    includeHistory: false, attachments: [], session: { id: "", messages: [], markdown: "", download: "" },
    loading: false, error: "", status: "", cost: "", ledger: "", startup: "", pendingCount: 0,
    request_mode: "auto", pixelPreview: "", presets: {}, presetName: "", lastParamsAvailable: false,
    autoLoadLast: false, backgroundBusy: false, switching: false, sessionError: "", connection: "未连接",
    mainBusy: false, queueBusy: false, maskUpload: null, customSizeDraft: "",
    tasks: [], queueData: { groups: [], log: "", gallery: [] }, selectedGroup: null, queueAttachments: [],
    taskAttachments: [], pngInputPath: "", pngFileName: "", pngPreviewUrl: "", pngRaw: "", pngParams: null,
    pngReferences: [], pngMissingRefs: [], pngApplyRefs: true, pngDragActive: false, pngBusy: false,
    nowSec: Math.floor(Date.now() / 1000), mainRequest: null, snapshotReady: false,
    taskForm: { model: "gemini-nano-banana-3", prompt: "", image_size: "8K", aspect_ratio: "16:9",
      nano_banana_task: "GENERATE", nano_banana_background: "AUTO", nano_banana_thinking: "MINIMAL",
      nano_banana_search_images: false, openai_quality: "auto", openai_format: "png", openai_compression: "",
      openai_background: "auto", openai_n: 1, openai_mask_path: "" },
    queueForm: { prompt: "", prompts: "", queue_mode: "repeat", count: 1, strategy: "随机种子扰动", model: "gemini-nano-banana-3",
      aspect_ratio: "16:9", image_size: "8K", enable_search: false, temperature: "0.9", top_p: "0.95",
      top_k: "40", max_output_tokens: "8192", system_instruction: "", save_png_parameters: true,
      nano_banana_task: "GENERATE", nano_banana_background: "AUTO", nano_banana_thinking: "MINIMAL",
      nano_banana_search_images: false, openai_quality: "auto", openai_format: "png", openai_compression: "",
      openai_background: "auto", openai_n: 1, openai_mask_path: "",
      array_image_size: "", array_aspect_ratio: "", array_nano_banana_thinking: "" },
    manual: { provider: "Google", mode: "background", remote_id: "", model: "gemini-nano-banana-3", refetch_missing: false },
    gifForm: { path: "", name: "", url: "", rows: 4, cols: 4, fps: 10, duration: 100, loop: true, busy: false, result: null },
    pngOptForm: { folders: "outputs", recursive: true, unmarked: false, reoptimize: false, watch: false,
      jobs: 1, level: 2, threshold: 30, hard_limit: 0 },
    pngOpt: { active: false, state: "等待手动启动", stats: null, recent: [], log: "", default_folder: "outputs" },
    presetsOpen: false, settingsOpen: false, manualOpen: false,
  });
  /** @type {EventSource | null} */
  let events = null;
  /** @type {ReturnType<typeof setTimeout> | null} */
  let costTimer = null;
  /** @type {ReturnType<typeof setInterval> | null} */
  let clockTimer = null;

  const p = /** @type {Record<string, any>} */ (state.params);
  function provider(model = p.model_name || "") { return String(model).startsWith("gpt-image-") ? "OpenAI" : "Google"; }
  const svc = useServices(state, provider);
  const thirdPartyPrice = '仅支持自动即时和普通队列，费用以第三方账单为准。';
  function applyServiceModel(/** @type {string} */ name, queue = false) {
    const model = svc.profile(name)?.local_model;
    if (!model) return;
    if (queue) Object.assign(state.queueForm, { model, image_size: '1K' });
    else {
      Object.assign(p, { model_name: model, image_size: '1K' });
      state.view = 'chat';
    }
    state.status = `已选择 ${model} · 1K，尚未发送。`;
  }
  function hasNano(model = p.model_name || "") { return model === "gemini-nano-banana-3"; }
  /** @param {any} value @param {boolean} [fallback] */
  function toBool(value, fallback = false) {
    if (value === undefined || value === null || value === "") return fallback;
    if (typeof value === "boolean") return value;
    if (typeof value === "number") return value !== 0;
    const text = String(value).trim().toLowerCase();
    if (["1", "true", "yes", "on"].includes(text)) return true;
    if (["0", "false", "no", "off"].includes(text)) return false;
    return fallback;
  }
  /** @param {any} value */
  function isCustomSizePattern(value) {
    return /^\s*\d+\s*[xX×]\s*\d+\s*$/.test(String(value || ""));
  }
  /** @param {any} value */
  function normalizeNb3CustomSize(value) {
    const match = String(value || "").trim().match(/^([1-9]\d{0,4})\s*[xX×]\s*([1-9]\d{0,4})$/);
    if (!match) return "";
    const w = Number(match[1]);
    const h = Number(match[2]);
    const area = w * h;
    if (area < 512 * 512 || area > 2048 * 2048) return "";
    if (Math.max(w, h) > 8 * Math.min(w, h)) return "";
    return `${w}x${h}`;
  }
  function applyCustomSize() {
    state.status = "";
    if (!hasNano() || (p.nano_banana_task || "GENERATE") !== "GENERATE" || state.request_mode !== "auto" || !state.boot?.keys?.vertex) {
      state.error = "自定义尺寸仅适用于已配置 Vertex 的 NB3 GENERATE，请选择自动方式。";
      return;
    }
    const size = normalizeNb3CustomSize(state.customSizeDraft);
    if (!size) {
      state.error = "请输入宽×高（例如 1536×1024），总像素须在 512² 至 2048² 之间，宽高比须在 1:8 至 8:1 之间。";
      return;
    }
    p.image_size = state.customSizeDraft = size;
    state.error = "";
    state.status = `已应用 Vertex 自定义尺寸 ${size}，尚未发送。`;
  }
  const OPENAI_DEFAULTS = { openai_quality: "auto", openai_format: "png", openai_compression: "",
    openai_background: "auto", openai_n: 1, openai_mask_path: "", openai_mask_target: "" };
  const PARAM_FIELDS = ["model_name", "nano_banana_task", "nano_banana_background", "nano_banana_thinking",
    "aspect_ratio", "image_size", "prompt", "temperature", "top_p", "top_k",
    "max_output_tokens", "system_instruction", "enable_search", "save_png_parameters", "nano_banana_search_images"];
  const BOOL_FIELDS = new Set(["enable_search", "save_png_parameters", "nano_banana_search_images"]);
  /** @param {Record<string, any>|null|undefined} source */
  function openaiSettings(source) {
    const root = source || {};
    const extra = root.extra && typeof root.extra === "object" ? root.extra : {};
    const pick = (/** @type {string} */ key, /** @type {any} */ fallback) => root[key] ?? extra[key] ?? fallback;
    const format = ["png", "jpeg", "webp"].includes(String(pick("openai_format", "png")).toLowerCase())
      ? String(pick("openai_format", "png")).toLowerCase() : "png";
    const quality = ["auto", "low", "medium", "high", "xhigh", "max"].includes(String(pick("openai_quality", "auto")).toLowerCase())
      ? String(pick("openai_quality", "auto")).toLowerCase() : "auto";
    const background = ["auto", "opaque", "transparent"].includes(String(pick("openai_background", "auto")).toLowerCase())
      ? String(pick("openai_background", "auto")).toLowerCase() : "auto";
    const n = Math.max(1, Math.min(10, Number(pick("openai_n", 1)) || 1));
    const rawCompression = pick("openai_compression", "");
    const compression = format !== "png" && rawCompression !== "" && rawCompression != null ? Number(rawCompression) : "";
    return { openai_quality: quality, openai_format: format, openai_compression: compression,
      openai_background: background, openai_n: n, openai_mask_path: "", openai_mask_target: "" };
  }
  /** @param {Record<string, any>} source @param {Record<string, any>} target */
  function applyParamSnapshot(source, target = state.params) {
    for (const key of PARAM_FIELDS) {
      if (source[key] === undefined) continue;
      if (BOOL_FIELDS.has(key)) {
        target[key] = toBool(source[key], key === "save_png_parameters");
      } else if (key === "image_size") {
        const raw = String(source[key] ?? "").trim();
        const normCustom = normalizeNb3CustomSize(raw);
        target[key] = normCustom || raw;
      } else if (key === "prompt" || key === "system_instruction") {
        target[key] = String(source[key] ?? "");
      } else {
        target[key] = source[key];
      }
    }
    if (!("prompt" in source)) target.prompt = "";
    if (!("system_instruction" in source)) target.system_instruction = "";
    Object.assign(target, openaiSettings(source));
    const rawExtra = source.extra && typeof source.extra === "object" ? JSON.parse(JSON.stringify(source.extra)) : {};
    for (const key of ["user_images", "user_image_fingerprints", "openai_mask_path", "openai_mask_target", "batch_prompts", "batch_item", "request_mode", "queue_mode", "batch_count", "strategy"]) delete rawExtra[key];
    target.extra = rawExtra;
  }
  function generationRoute(taskPage = false) {
    const form = taskPage ? state.taskForm : p;
    const model = taskPage ? form.model : form.model_name;
    const explicit = taskPage || state.request_mode === "background";
    const history = !taskPage && state.includeHistory;
    const standard = { mode: "standard", error: "" };
    const background = { mode: "background", error: "" };
    if (svc.custom(provider(model))) {
      if (explicit || state.request_mode !== 'auto' || history) return {mode:'', error:'自定义服务仅支持自动即时发送，不可携带历史或提交后台 / Batch。'};
      return {mode:'standard', error:svc.mismatch(model)};
    }
    if (explicit && history) return { mode: "", error: "Background 不支持携带历史，请切换为自动方式。" };
    if (!hasNano(model)) {
      if (explicit && provider(model) === "Google") return { mode: "", error: "Google Background 仅支持 NB3，请切换为自动方式。" };
      return explicit ? background : standard;
    }
    const task = form.nano_banana_task || "GENERATE";
    const search = form.enable_search || form.nano_banana_search_images;
    if (search && task !== "GENERATE") return { mode: "", error: "NB3 搜索仅适用于 GENERATE，请关闭搜索或切换任务。" };
    const files = taskPage ? state.taskAttachments : state.attachments;
    const video = files.some((/** @type {any} */ f) => /\.(mp4|mpeg|mpg|mov|avi|flv|webm|wmv|3gp)$/i.test(f.path || f.name));
    const keys = state.boot?.keys;
    const vertexOnly = keys?.vertex && !keys.google && !state.googleKey.trim();
    const custom = isCustomSizePattern(form.image_size);
    const supported = ["GENERATE", "LAYERS", "SEGMENT", "DENSE_SEGMENT", "DEPTH", "NORMALS"].includes(task);
    const reason = history ? "携带历史" : search ? "搜索" : custom ? "自定义尺寸" : video ? "视频附件"
      : !supported ? task : vertexOnly ? "仅 Vertex 服务账号认证" : "";
    if (reason && explicit) return { mode: "", error: `NB3 Background 不支持${reason}，请在主页面选择自动方式即时发送。` };
    if (custom && !keys?.vertex) return { mode: "", error: "NB3 自定义尺寸需要配置 Vertex 项目。" };
    return reason ? standard : background;
  }

  let costSequence = 0;
  async function refreshCost() {
    const sequence = ++costSequence;
    if (!state.boot || !state.params.model_name || state.view === 'services') return;
    if (state.view === "queue") {
      const group = state.queueData.groups.find((/** @type {any} */ item) => item.id === state.selectedGroup);
      state.pixelPreview = "";
      if (group && svc.stale(group)) state.cost = '服务已更改，请重新保存任务组。';
      else if (group && svc.custom(svc.owner(group))) state.cost = thirdPartyPrice;
      else if (!group) {
        state.cost = "选择任务组后分别显示普通队列与 Batch 预估；未选择时不借用主页参数，未知金额显示待核算。";
      } else {
        const stdText = group.standard_estimate_usd == null ? "待核算（以 usage / 账单为准）" : `≈ $${Number(group.standard_estimate_usd).toFixed(4)} USD`;
        const batchText = group.estimate_usd == null ? "待核算（以 usage / 账单为准）" : `≈ $${Number(group.estimate_usd).toFixed(4)} USD`;
        state.cost = `共 ${group.total} 项 ｜ 普通队列（Standard）：${stdText} ｜ 服务端 Batch（半价口径）：${batchText}`;
      }
      return;
    }
    const form = state.view === "tasks" ? state.taskForm : state.params;
    const model = form.model || form.model_name;
    if (svc.custom(provider(model))) { state.pixelPreview = ''; state.cost = thirdPartyPrice; return; }
    if (state.view === "chat" && state.request_mode === "batch") {
      state.cost = "Batch 尚未提交：主页保存输入后，请在智能队列显式选择已保存任务组并查看该组明细；未知金额显示待核算，不计 standard 价。";
      state.pixelPreview = "";
      return;
    }
    const { mode, error } = generationRoute(state.view === "tasks");
    if (error) { state.cost = error; state.pixelPreview = ""; return; }
    if (!String(form.image_size || "").trim()) {
      state.cost = "当前尺寸已清空，请先重新选择有效尺寸后再核算预估费用。";
      state.pixelPreview = "";
      return;
    }
    try {
      const item = await api("/api/estimate", "POST", { model, mode, size: form.image_size || "1K",
        quality: provider(model) === "OpenAI" ? form.openai_quality || "auto" : "auto" });
      if (sequence !== costSequence) return;
      state.cost = `${mode === "background" ? "Background" : "即时"} · ${item.display}\n${item.basis}`;
      if (provider(model) === "OpenAI") {
        const pixels = await api("/api/openai-size", "POST", { model, aspect_ratio: form.aspect_ratio, image_size: form.image_size });
        if (sequence !== costSequence) return;
        state.pixelPreview = `GPT Image 请求配置：${pixels.size} · ${form.openai_format || "png"} · ${form.openai_quality || "auto"} · ${form.openai_background || "auto"} · ${form.openai_n || 1} 张${form.openai_mask_path ? " · 含蒙版" : ""}`;
      } else { state.pixelPreview = ""; }
    } catch (error) { if (sequence === costSequence) state.cost = String(error); }
  }
  function scheduleCost() {
    ++costSequence;
    state.pixelPreview = '';
    if (costTimer) clearTimeout(costTimer);
    costTimer = setTimeout(refreshCost, 120);
  }

  let sessionSequence = 0, refreshAfterSend = false, recoverSession = false;
  async function loadSession() {
    const id = state.session.id;
    if (!id || state.switching || state.loading) return;
    const sequence = ++sessionSequence;
    try {
      const session = await api(`/api/sessions/${encodeURIComponent(id)}`);
      if (sequence !== sessionSequence || state.session.id !== id) return;
      if (session.id !== id) throw new Error("会话 ID 不匹配");
      state.session = session;
      state.sessionError = "";
    } catch (error) {
      if (sequence === sessionSequence && state.session.id === id) state.sessionError = `会话刷新失败，请重试。${String(error)}`;
    }
  }
  async function newConversation() {
    if (state.mainBusy || state.loading || state.switching) return;
    state.switching = true;
    ++sessionSequence;
    try {
      state.session = await api("/api/sessions", "POST");
      state.mainRequest = null;
      state.sessionError = state.error = state.status = "";
      try { localStorage.setItem("banana-session", state.session.id); }
      catch { state.error = "浏览器未保存会话 ID，刷新后可能无法自动恢复。"; }
      state.attachments = [];
      clearMask();
      p.prompt = state.customSizeDraft = "";
    } catch (error) { state.error = `新建会话失败，请重试。${String(error)}`; }
    finally { state.switching = false; }
  }
  /** @param {Record<string, any>} snapshot */
  function applySnapshot(snapshot) {
    state.nowSec = Math.floor(Date.now() / 1000);
    state.snapshotReady = Array.isArray(snapshot.tasks);
    state.tasks = snapshot.tasks || [];
    state.queueData = snapshot.queue || state.queueData;
    if (snapshot.png_optimizer) state.pngOpt = snapshot.png_optimizer;
    state.ledger = plainLedger(snapshot.ledger || "");
    state.startup = snapshot.startup || "";
    state.pendingCount = state.tasks.filter((/** @type {any} */ job) => !["completed", "failed", "cancelled", "expired", "incomplete", "partial", "unknown"].includes(job.status)).length;
    const ids = state.queueData.groups.map((/** @type {any} */ group) => group.id);
    if (!ids.includes(state.selectedGroup)) state.selectedGroup = null;
    if (state.view === "queue") scheduleCost();
    // A changed snapshot may be followed only by keepalives. Don't lose it during a POST.
    if (state.loading) refreshAfterSend = true;
    else if (recoverSession || state.session.messages.some((/** @type {any} */ m) => m.pending)) {
      recoverSession = false;
      loadSession();
    }
  }
  function connectEvents() {
    if (events) events.close();
    state.connection = "连接中";
    state.snapshotReady = false;
    const source = events = new EventSource("/api/events");
    source.addEventListener("open", () => { if (events === source) state.connection = "已连接"; });
    source.addEventListener("error", () => {
      if (events !== source) return;
      state.snapshotReady = false;
      recoverSession = true;
      state.connection = source.readyState === EventSource.CLOSED ? "已断开" : "重连中";
    });
    source.addEventListener("snapshot", (event) => {
      if (events !== source) return;
      try { applySnapshot(JSON.parse(/** @type {MessageEvent} */ (event).data)); } catch (error) { console.error(error); }
    });
  }
  async function init() {
    try {
      const boot = await api("/api/bootstrap");
      let savedSession = "";
      try { savedSession = localStorage.getItem("banana-session") || ""; } catch {}
      if (savedSession) {
        try {
          const session = await api(`/api/sessions/${encodeURIComponent(savedSession)}`);
          if (session.id !== savedSession) throw new Error("会话 ID 不匹配");
          state.session = session;
        } catch (error) {
          if (/** @type {any} */ (error).status !== 404) throw error;
          savedSession = "";
        }
      }
      if (!savedSession) await newConversation();
      if (!state.session.id) return;
      state.boot = boot;
      Object.assign(state.params, state.boot.defaults);
      Object.assign(state.params, openaiSettings(state.boot.defaults));
      state.queueForm.aspect_ratio = (state.boot.aspects || [])[0] || state.queueForm.aspect_ratio;
      state.taskForm.aspect_ratio = (state.boot.aspects || [])[0] || state.taskForm.aspect_ratio;
      state.startup = state.boot.startup;
      state.ledger = plainLedger(state.boot.ledger);
      loadPresets();
      try { state.autoLoadLast = localStorage.getItem("banana-auto-load-last") === "1"; } catch {}
      if (state.autoLoadLast) {
        await nextTick(); // Let model watchers normalize startup defaults before the read snapshot.
        await loadLastParams({ silent: true });
      }
      try {
        const opt = await api("/api/plugins/png-optimizer/status");
        state.pngOpt = opt;
        if (opt.default_folder && state.pngOptForm.folders === "outputs") {
          state.pngOptForm.folders = opt.default_folder;
        }
      } catch {}
      await refreshCost();
      connectEvents();
      if (!clockTimer) {
        clockTimer = setInterval(() => { state.nowSec = Math.floor(Date.now() / 1000); }, 1000);
      }
    } catch (error) { state.connection = "未连接"; state.error = `无法连接本地服务，请刷新重试。${String(error)}`; }
  }

  /** @typedef {"main"|"task"|"queue"} Target */
  let uploadId = 0;
  /** @param {Target} target @param {File[]} files */
  function appendFiles(target, files) {
    if (!files.length || (target === "main" && state.switching)) return;
    // Each batch owns only these slots. Removal or draft replacement detaches them.
    const slots = files.map(file => reactive({ path: `pending:${++uploadId}`, name: file.name, file, status: "uploading", error: "" }));
    attachmentList(target).push(...slots);
    return fillSlots(target, slots);
  }
  /** @param {Target} target @param {any[]} slots */
  async function fillSlots(target, slots) {
    const sessionId = state.session.id;
    const list = attachmentList(target);
    const current = () => list === attachmentList(target) && (target !== "main" || state.session.id === sessionId);
    try {
      const files = await uploadFiles(slots.map(slot => slot.file));
      if (!current()) return;
      if (!Array.isArray(files) || files.length !== slots.length || files.some(file => !file?.path?.trim())) throw new Error("上传结果不完整");
      slots.forEach((slot, index) => {
        if (!list.includes(slot)) return;
        if (target === "main" && p.openai_mask_target === slot.path) p.openai_mask_target = files[index].path;
        // Keep object identity while a mask is bound to this image.
        delete slot.file;
        delete slot.status;
        delete slot.error;
        Object.assign(slot, files[index]);
      });
    } catch (error) {
      if (!current()) return;
      for (const slot of slots) {
        if (list.includes(slot)) Object.assign(slot, { status: "failed", error: String(error) });
      }
    }
  }
  /** @param {Target} target @param {string} path */
  function retryAttachment(target, path) {
    const slot = attachmentList(target).find((/** @type {any} */ item) => item.path === path);
    if (slot?.status !== "failed") return;
    Object.assign(slot, { status: "uploading", error: "" });
    return fillSlots(target, [slot]);
  }
  /** @param {Target} target */
  function uploadsBlocked(target) {
    if (attachmentList(target).some((/** @type {any} */ item) => item.status || !item.path)) return true;
    return target === "main" && Boolean(state.maskUpload || (p.openai_mask_path && !maskTarget()));
  }
  /** @param {Target} target */
  function checkUploads(target) {
    if (!uploadsBlocked(target)) return true;
    state.error = "请等待附件或蒙版上传完成，失败项请重试或移除，并确认蒙版目标图。";
    return false;
  }
  /** @param {Event} event @param {Target} target */
  async function upload(event, target) {
    const input = /** @type {HTMLInputElement} */ (event.target);
    const files = Array.from(input.files || []);
    input.value = "";
    return appendFiles(target, files);
  }
  /** @param {"main"|"task"|"queue"} target @param {string} path */
  function removeAttachment(target, path) {
    const list = attachmentList(target);
    const at = list.findIndex((/** @type {any} */ file) => file.path === path);
    if (at < 0) return;
    list.splice(at, 1);
    if (target === "main" && p.openai_mask_target === path) clearMask();
  }
  /** @param {"main"|"task"|"queue"} target */
  function attachmentList(target) {
    return target === "main" ? state.attachments : state[`${target}Attachments`];
  }
  /** @param {any} file */
  function isImageFile(file) {
    return /\.(png|jpe?g|webp|gif|bmp|svg)$/i.test(String(file?.name || file?.path || ""));
  }
  /** @param {DragEvent} event @param {"main"|"task"|"queue"} target */
  async function drop(event, target) {
    return appendFiles(target, Array.from(event.dataTransfer?.files || []));
  }
  /** @param {EventTarget | null} target */
  function resizeTextarea(target) {
    if (!(target instanceof HTMLTextAreaElement)) return;
    target.style.height = "auto";
    const limit = Math.max(180, Math.floor(window.innerHeight * 0.48));
    const minHeight = target.classList.contains("prompt-input") ? 150 : 120;
    target.style.height = Math.max(minHeight, Math.min(target.scrollHeight + 4, limit)) + "px";
    target.style.overflowY = "auto";
  }
  /** @param {Event} event */
  function autoGrow(event) {
    resizeTextarea(event.target);
  }
  function syncPromptHeights() {
    nextTick(() => {
      document.querySelectorAll("textarea.autogrow").forEach((el) => resizeTextarea(el));
    });
  }
  function resetPromptHeight() {
    const el = document.querySelector(".prompt-input");
    if (el && el instanceof HTMLElement) { el.style.height = ""; el.style.overflowY = "auto"; }
  }
  function loadPresets() {
    try { state.presets = JSON.parse(localStorage.getItem("banana-studio-presets") || "{}") || {}; }
    catch { state.error = "读取浏览器预设失败，请检查本地存储权限和数据。"; }
  }
  /** @param {Record<string, any>} next */
  function persistPresets(next) {
    state.status = "";
    try { localStorage.setItem("banana-studio-presets", JSON.stringify(next)); }
    catch (error) { state.error = `预设写入失败，请检查浏览器存储权限和空间。${String(error)}`; return false; }
    state.presets = next;
    state.error = "";
    return true;
  }
  function savePreset() {
    const name = String(state.presetName || "").trim();
    if (!name) { state.error = "请输入预设名称"; return; }
    const copy = JSON.parse(JSON.stringify(state.params));
    copy.openai_mask_path = "";
    copy.openai_mask_target = "";
    if (copy.extra && typeof copy.extra === "object") {
      delete copy.extra.openai_mask_path;
      delete copy.extra.openai_mask_target;
      delete copy.extra.user_images;
      delete copy.extra.user_image_fingerprints;
    }
    if (!persistPresets({ ...state.presets, [name]: copy })) return;
    state.status = `已保存预设：${name}（仅参数，不含 API Key）`;
  }
  function loadPreset() {
    const name = String(state.presetName || "").trim();
    if (!state.presets[name]) { state.error = "请选择已保存的预设"; return; }
    clearMask();
    state.attachments = state.attachments.filter((/** @type {any} */ item) => !item.status);
    applyParamSnapshot(JSON.parse(JSON.stringify(state.presets[name])));
    syncPromptHeights();
    state.status = `已载入预设：${name}`;
  }
  function deletePreset() {
    const name = String(state.presetName || "").trim();
    if (!state.presets[name]) { state.error = "请选择要删除的预设"; return; }
    const next = { ...state.presets };
    delete next[name];
    if (persistPresets(next)) state.presetName = "";
  }
  function toggleAutoLoadLast() {
    try { localStorage.setItem("banana-auto-load-last", state.autoLoadLast ? "1" : "0"); }
    catch (error) {
      state.autoLoadLast = !state.autoLoadLast;
      state.status = "";
      state.error = `自动读取设置保存失败。${String(error)}`;
      return;
    }
    state.error = "";
    state.status = state.autoLoadLast
      ? "已开启：下次打开工作台时自动读取上次生成参数（不自动发送）。"
      : "已关闭启动自动读取上次参数；恢复使用默认参数。";
  }
  const lastRead = { main: 0, queue: 0, task: 0 };
  /** @param {Target} target @param {boolean} [silent] */
  async function readLastParams(target, silent = false) {
    const request = ++lastRead[target];
    const list = attachmentList(target), slots = [...list];
    const snapshot = () => JSON.stringify(target === "main" ? [p, maskRevision, promptRevision] : state[`${target}Form`]);
    const original = snapshot();
    // Completing a pending upload updates its slot in place. Adding/removing a
    // slot or editing a form while reading parameters supersedes this request.
    const current = () => request === lastRead[target] && list === attachmentList(target) &&
      slots.length === list.length && slots.every((item, i) => list[i] === item) && original === snapshot();
    try {
      const data = await api("/api/last_params");
      if (!current()) return;
      if (target === "main") state.lastParamsAvailable = Boolean(data.exists);
      if (!data.exists) {
        if (!silent) state.error = "还没有保存过上次生成参数";
        return;
      }
      return { params: data.params, current };
    } catch (error) { if (!silent && current()) state.error = String(error); }
  }
  /** @param {{silent?: boolean}} [opts] */
  async function loadLastParams(opts = {}) {
    try {
      const data = await readLastParams("main", opts.silent);
      if (!data?.current()) return;
      const hadAttachments = state.attachments.length;
      clearMask();
      applyParamSnapshot(data.params);
      if (!opts.silent) {
        state.attachments = [];
        const clearedNote = hadAttachments ? `，已清空原有 ${hadAttachments} 个附件` : "";
        state.status = `已载入上次参数（${state.params.model_name || ""} · ${state.params.image_size || "请重选尺寸"}${clearedNote}）；未发送任何请求`;
      }
      syncPromptHeights();
      scheduleCost();
    } catch (error) { if (!opts.silent) state.error = String(error); }
  }
  async function loadLastParamsToQueue() {
    try {
      const data = await readLastParams("queue");
      if (!data?.current()) return;
      const src = data.params || {};
      const target = state.queueForm;
      const hadAttachments = state.queueAttachments.length;
      state.queueAttachments = [];
      if (src.model_name) target.model = src.model_name;
      target.nano_banana_task = src.nano_banana_task || "GENERATE";
      target.nano_banana_background = src.nano_banana_background || "AUTO";
      target.nano_banana_thinking = src.nano_banana_thinking || "MINIMAL";
      target.nano_banana_search_images = toBool(src.nano_banana_search_images, false);
      target.enable_search = toBool(src.enable_search, false);
      target.save_png_parameters = toBool(src.save_png_parameters, true);
      target.system_instruction = String(src.system_instruction ?? "");
      target.temperature = src.temperature ?? "0.9";
      target.top_p = src.top_p ?? "0.95";
      target.top_k = src.top_k ?? "40";
      target.max_output_tokens = src.max_output_tokens ?? "8192";
      if (src.aspect_ratio !== undefined) target.aspect_ratio = src.aspect_ratio;
      if (src.image_size !== undefined) {
        const raw = String(src.image_size ?? "").trim();
        target.image_size = normalizeNb3CustomSize(raw) || raw;
      }
      const mapped = openaiSettings(src);
      Object.assign(target, { openai_quality: mapped.openai_quality, openai_format: "png",
        openai_compression: "", openai_background: "auto", openai_n: 1, openai_mask_path: "", openai_mask_target: "" });
      target.array_image_size = "";
      target.array_aspect_ratio = "";
      target.array_nano_banana_thinking = "";
      const extra = src.extra && typeof src.extra === "object" ? src.extra : {};
      const extraQueueMode = String(extra.queue_mode || "").trim().toLowerCase();
      const extraBatchCount = Number(extra.batch_count || 0);
      const extraStrategy = String(extra.strategy || "").trim();
      const validStrategies = new Set(["随机种子扰动", "风格轮换", "仅参数变化"]);
      const rawBatch = Array.isArray(extra.batch_prompts)
        ? extra.batch_prompts.map((/** @type {any} */ item) => String(item ?? "").trim()).filter(Boolean)
        : [];
      let modeNote = "单提示词模式（1 项）";
      if ((extraQueueMode === "prompts" || !extraQueueMode) && rawBatch.length > 1) {
        target.queue_mode = "prompts";
        target.prompts = rawBatch.join("\n");
        target.prompt = "";
        target.count = 1;
        target.strategy = "仅参数变化";
        modeNote = `多提示词任务包（${rawBatch.length} 项）`;
      } else {
        target.queue_mode = "repeat";
        target.count = 1;
        target.strategy = validStrategies.has(extraStrategy) ? extraStrategy : "仅参数变化";
        target.prompt = String(src.prompt ?? "");
        target.prompts = "";
        if (extraQueueMode === "repeat" && extraBatchCount > 1) {
          modeNote = `单提示词重复抽卡（上次 ${extraBatchCount} 次，安全重置为 1 次 · 策略：${target.strategy}）`;
        }
      }
      const clearedNote = hadAttachments ? `，已清空原有 ${hadAttachments} 个队列附件` : "";
      state.status = `已将上次参数载入智能队列表单（${target.model} · ${target.image_size || "请重选尺寸"} · ${modeNote}${clearedNote}）；旧队列参数数组已重置，尚未保存或发送。`;
      syncPromptHeights();
    } catch (error) { state.error = String(error); }
  }
  async function loadLastParamsToTask() {
    try {
      const data = await readLastParams("task");
      if (!data?.current()) return;
      const src = data.params || {};
      const target = state.taskForm;
      const hadAttachments = state.taskAttachments.length;
      state.taskAttachments = [];
      target.enable_search = toBool(src.enable_search);
      if (src.model_name) target.model = src.model_name;
      target.nano_banana_task = src.nano_banana_task || "GENERATE";
      target.nano_banana_background = src.nano_banana_background || "AUTO";
      target.nano_banana_thinking = src.nano_banana_thinking || "MINIMAL";
      target.nano_banana_search_images = toBool(src.nano_banana_search_images, false);
      target.prompt = String(src.prompt ?? "");
      if (src.aspect_ratio !== undefined) target.aspect_ratio = src.aspect_ratio;
      if (src.image_size !== undefined) {
        const raw = String(src.image_size ?? "").trim();
        target.image_size = normalizeNb3CustomSize(raw) || raw;
      }
      const mapped = openaiSettings(src);
      Object.assign(target, { openai_quality: mapped.openai_quality, openai_format: "png",
        openai_compression: "", openai_background: "auto", openai_n: 1, openai_mask_path: "", openai_mask_target: "" });
      const clearedNote = hadAttachments ? `，已清空原有 ${hadAttachments} 个附件` : "";
      state.status = `已将上次参数载入 Background 表单（${target.model} · ${target.image_size || "请重选尺寸"}${clearedNote}）；尚未发送。`;
      syncPromptHeights();
      scheduleCost();
    } catch (error) { state.error = String(error); }
  }
  /** @param {any[]} list */
  function paths(list) { return list.map((file) => file.path); }
  /** @param {string} text */
  function applyPresetText(text) {
    const match = String(text || "").match(/^Model:\s*(.*?),\s*Size:/);
    return match ? match[1] : text;
  }

  // Synchronous revisions distinguish retyping the same text from no edit.
  let promptRevision = 0, queueRevision = 0, promptsRevision = 0, maskRevision = 0;
  watch(() => p.prompt, () => { ++promptRevision; }, { flush: "sync" });
  watch(() => state.queueForm.prompt, () => { ++queueRevision; }, { flush: "sync" });
  watch(() => state.queueForm.prompts, () => { ++promptsRevision; }, { flush: "sync" });
  watch(() => [p.openai_mask_path, p.openai_mask_target, state.maskUpload], () => { ++maskRevision; }, { flush: "sync" });

  /** @param {any[]} list */
  function submittedFiles(list) {
    const sent = new Set(list);
    // Keep the live list so new uploads can still finish in their reserved slots.
    return (/** @type {any} */ keep = null) => {
      for (let i = list.length - 1; i >= 0; --i) {
        if (sent.has(list[i]) && list[i] !== keep) list.splice(i, 1);
      }
    };
  }
  /** @param {number} seconds */
  function elapsed(seconds) {
    const n = Math.max(0, Math.floor(seconds));
    return n < 60 ? `${n} 秒` : `${Math.floor(n / 60)} 分 ${n % 60} 秒`;
  }
  function requestProgress() {
    const r = state.mainRequest;
    if (!r || r.session !== state.session.id) return null;
    const duration = elapsed((r.end ?? state.nowSec) - r.start);
    const label = r.label || (state.nowSec <= r.start ? '正在发送' : r.background ? '等待服务端确认任务' : '等待生成结果');
    return { label, duration, active: r.end == null, failed: r.failed };
  }
  /** @param {Record<string, any>} msg */
  function jobProgress(msg) {
    const job = state.tasks.find((/** @type {any} */ j) => j.id === msg.job);
    const finalized = msg.pending === false && msg.status;
    const paused = !finalized && (job ? job.paused_local || job.status === 'paused_local' : msg.paused);
    const status = finalized || (paused ? 'paused_local' : job?.status || msg.status || 'submitted');
    const done = ['completed','succeeded','failed','partial','cancelled','canceled','expired','incomplete','unknown','missing'].includes(status);
    const live = !done && !paused;
    const synced = state.snapshotReady && state.connection === '已连接' && job;
    const start = Date.parse(job?.created_at || msg.created_at);
    const end = live ? state.nowSec : Date.parse(job?.updated_at || msg.updated_at) / 1000;
    const duration = Number.isFinite(start) && Number.isFinite(end) ? elapsed(end - start / 1000) : '';
    const details = [];
    if (duration) details.push(`${paused ? '暂停前' : '历时'} ${duration}`);
    if (live && job?.remote_status) details.push(`远端${statusLabel(job.remote_status)}`);
    if (job?.poll_attempts) details.push(`已查询 ${job.poll_attempts} 次`);
    if (!done && !synced) details.push(state.connection === '已连接' ? '等待任务快照' : `SSE ${state.connection}，显示上次状态`);
    if (live && synced) {
      const wait = Math.ceil(job.next_check_at - state.nowSec);
      details.push(wait > 0 ? `预计 ${elapsed(wait)}后查询` : '等待服务端更新');
    }
    if (paused) details.push('远端可能仍在运行并计费');
    if (done && msg.pending) details.push('等待会话同步结果');
    return { label: statusLabel(status), details: details.join(' · '), paused, active: Boolean(live && synced),
      failed: done && !['completed','succeeded'].includes(status), error: msg.pending && job?.error };
  }
  async function send() {
    if (state.mainBusy || state.loading || state.switching || !checkUploads("main")) return;
    if (!String(state.params.image_size || "").trim()) { state.error = "请先重新选择有效尺寸后再发送。"; return; }
    const blankAllowed = hasNano() && ["MASK_EDIT", "UPSCALE"].includes(state.params.nano_banana_task) && state.attachments.length > 0;
    if (!String(state.params.prompt || "").trim() && !state.attachments.length) { state.error = "请输入 Prompt 或上传参考图"; return; }
    if (!String(state.params.prompt || "").trim() && !blankAllowed) { state.error = "此 NB3 任务仍需要 Prompt；可改用 MASK_EDIT / UPSCALE 配附件"; return; }
    if (state.request_mode === "batch" && !svc.custom(provider())) { await saveMainAsQueue(); return; }
    const route = generationRoute();
    if (route.error) { state.error = route.error; return; }
    ++sessionSequence;
    const list = state.attachments, removeSent = submittedFiles(list);
    const prompt = promptRevision, mask = maskRevision;
    state.mainBusy = state.loading = true; state.error = "";
    const session = state.session.id;
    state.nowSec = Math.floor(Date.now() / 1000);
    state.mainRequest = { session, start: Date.now() / 1000, background: route.mode === 'background' };
    state.status = state.includeHistory ? "已开启携带历史消息，正在发送…" : "正在发送，不携带历史消息…";
    try {
      const result = await api("/api/generate", "POST", {
        prompt: state.params.prompt || "", params: { ...state.params }, images: paths(state.attachments),
        include_history: state.includeHistory, session_id: state.session.id,
        request_mode: state.request_mode,
        ...svc.request(provider()),
      });
      if (session !== state.session.id) return;
      if (result.session?.id !== session) throw new Error('会话 ID 不匹配');
      state.session = result.session;
      state.sessionError = "";
      if (list === state.attachments) {
        if (mask === maskRevision) clearMask();
        removeSent(maskTarget());
        if (prompt === promptRevision) {
          p.prompt = "";
          resetPromptHeight();
        }
      }
      state.status = '';
      if (result.kind === 'job') {
        state.mainRequest = null;
        if (result.job?.id && !state.tasks.some((/** @type {any} */ j) => j.id === result.job.id)) state.tasks.unshift(result.job);
        nextTick(() => {
          if (session !== state.session.id || state.view !== 'chat') return;
          const list = document.querySelector('.message-list');
          if (list) list.scrollTop = list.scrollHeight;
        });
      } else Object.assign(state.mainRequest, { label: '生成完成', end: Date.now() / 1000 });
      scheduleCost();
    } catch (error) {
      if (session !== state.session.id) return;
      state.status = '';
      state.error = `请求失败：${String(error)}`;
      Object.assign(state.mainRequest, { label: '请求失败', end: Date.now() / 1000, failed: true });
    }
    finally {
      state.mainBusy = state.loading = false;
      if (refreshAfterSend && session === state.session.id) {
        recoverSession = false;
        loadSession();
      }
      refreshAfterSend = false;
    }
  }
  async function saveMainAsQueue() {
    if (state.mainBusy || state.loading || state.switching || !checkUploads("main")) return;
    if (!String(state.params.image_size || "").trim()) { state.error = "请先重新选择有效尺寸后再保存任务组。"; return; }
    if (!String(state.params.prompt || "").trim() && !state.attachments.length) { state.error = "请输入 Prompt 或上传参考图"; return; }
    const draft = () => JSON.stringify([p, paths(state.attachments), promptRevision, maskRevision, state.request_mode]);
    const saved = draft(), list = state.attachments;
    state.mainBusy = true;
    state.error = "";
    try {
      const result = await api("/api/queue/groups", "POST", {
        queue_mode: "repeat", prompt: state.params.prompt || "", count: 1, strategy: "仅参数变化",
        model: state.params.model_name, params: { ...state.params, model_name: state.params.model_name },
        images: paths(state.attachments), ...svc.request(provider()),
      });
      state.queueData = result;
      if (state.view === "chat" && list === state.attachments && saved === draft()) {
        state.selectedGroup = null;
        state.view = "queue";
      }
      state.status = "已把主页面输入保存为单提示词任务组（默认 1 项）；尚未发送。请显式选择该组，再点击 Batch 提交。";
    } catch (error) { state.error = `保存任务组失败：${String(error)}`; }
    finally { state.mainBusy = false; }
  }

  let pngSequence = 0;
  function readPng() {
    if (!state.pngInputPath) { state.error = "请先上传 PNG"; return; }
    return loadPng();
  }
  /** @param {File} [file] @param {string} [note] */
  async function loadPng(file, note = "") {
    // One generation owns the entire upload/read chain, including errors and cleanup.
    const sequence = ++pngSequence;
    Object.assign(state, { pngBusy: true, pngRaw: "", pngParams: null, pngReferences: [],
      pngMissingRefs: [], error: "", status: file ? "正在上传 PNG…" : "正在读取 PNG 参数…" });
    try {
      if (file) {
        Object.assign(state, { pngInputPath: "", pngFileName: "", pngPreviewUrl: "" });
        const [item] = await uploadFiles([file]);
        if (sequence !== pngSequence) return;
        if (!item?.path) throw new Error("未返回文件路径");
        state.pngInputPath = item.path;
        state.pngFileName = item.name || file.name;
        state.pngPreviewUrl = item.url || "";
        state.status = "正在读取 PNG 参数…";
      }
      const data = await api("/api/png/read", "POST", { path: state.pngInputPath });
      if (sequence !== pngSequence) return;
      const rawRefs = Array.isArray(data.references) ? data.references : [];
      state.pngReferences = rawRefs.map((/** @type {any} */ item, /** @type {number} */ idx) => {
        const candidates = Array.isArray(item.candidates) ? item.candidates : [];
        const needsConfirm = Boolean(item.requires_confirm ?? (item.matched_by_name && !item.hash_verified));
        const ambiguous = Boolean(item.ambiguous || (needsConfirm && candidates.length > 1));
        const defaultPath = (!ambiguous && item.path) ? String(item.path) : "";
        return {
          ...item,
          _key: item.path || `${item.requested_name || item.name || "ref"}_${idx}`,
          candidates,
          requires_confirm: needsConfirm,
          ambiguous,
          confirmed: !needsConfirm && Boolean(item.exists && defaultPath),
          selectedPath: !needsConfirm ? defaultPath : (ambiguous ? "" : defaultPath),
        };
      });
      state.pngRaw = data.raw || "";
      state.pngParams = data.params || null;
      state.pngMissingRefs = Array.isArray(data.missing_references) ? data.missing_references : [];
      const readyRefs = state.pngReferences.filter((/** @type {any} */ item) => item.exists && !item.requires_confirm).length;
      const confirmRefs = state.pngReferences.filter((/** @type {any} */ item) => item.exists && item.requires_confirm).length;
      const missRefs = state.pngMissingRefs.length;
      const refParts = [];
      if (readyRefs) refParts.push(`${readyRefs} 张可直接恢复`);
      if (confirmRefs) refParts.push(`${confirmRefs} 张按名匹配候选待确认（默认不恢复）`);
      if (missRefs) refParts.push(`${missRefs} 张本地已不存在`);
      const refText = refParts.length ? `；检测到参考图：${refParts.join("、")}` : "";
      state.status = data.params
        ? `已读取 PNG 参数${refText}；点击下方按钮可应用到主页面或智能队列。`
        : "该 PNG 未包含可解析的 Studio / WebUI 参数。";
      state.status += note;
    } catch (error) {
      if (sequence !== pngSequence) return;
      state.status = "";
      state.error = `${state.pngInputPath ? "读取" : "上传"} PNG 失败：${String(error)}`;
    } finally {
      if (sequence === pngSequence) state.pngBusy = false;
    }
  }
  /** @param {Record<string, any>} ref @param {string} candPath */
  function selectPngRefCandidate(ref, candPath) {
    if (!ref) return;
    const chosen = String(candPath || "");
    ref.selectedPath = chosen;
    ref.confirmed = Boolean(chosen);
  }
  function pngReadyRefCount() {
    return state.pngReferences.filter((/** @type {any} */ item) => item.exists && !item.requires_confirm).length;
  }
  function pngPendingConfirmCount() {
    return state.pngReferences.filter((/** @type {any} */ item) => item.exists && item.requires_confirm && !(item.confirmed && item.selectedPath)).length;
  }
  function collectSelectedPngRefs() {
    /** @type {Array<{path: string, name: string, url: string}>} */
    const restored = [];
    let unconfirmedCount = 0;
    if (!state.pngApplyRefs) return { restored, unconfirmedCount };
    for (const item of state.pngReferences) {
      if (!item || !item.exists) continue;
      const needsConfirm = Boolean(item.requires_confirm);
      const chosenPath = String(item.selectedPath || "");
      if (needsConfirm && (!item.confirmed || !chosenPath)) {
        unconfirmedCount += 1;
        continue;
      }
      const finalPath = chosenPath || String(item.path || "");
      if (!finalPath) {
        if (needsConfirm) unconfirmedCount += 1;
        continue;
      }
      const cand = (item.candidates || []).find((/** @type {any} */ c) => c.path === finalPath) || null;
      restored.push({
        path: finalPath,
        name: cand?.name || item.name || finalPath.split("/").pop() || finalPath,
        url: cand?.url || item.url || "",
      });
    }
    return { restored, unconfirmedCount };
  }
  /** @param {number|null|undefined} bytes */
  function formatBytes(bytes) {
    const n = Number(bytes || 0);
    if (!Number.isFinite(n) || n <= 0) return "";
    if (n < 1024) return `${n} B`;
    if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
    return `${(n / (1024 * 1024)).toFixed(2)} MB`;
  }
  /** @param {File} file */
  function isPngFile(file) {
    return Boolean(file && (String(file.type || "").toLowerCase() === "image/png" || /\.png$/i.test(String(file.name || ""))));
  }
  /** @param {File[]} fileList */
  async function handlePngFiles(fileList) {
    const all = Array.from(fileList || []);
    if (!all.length) return;
    const pngs = all.filter((file) => isPngFile(file));
    if (!pngs.length) {
      state.error = `仅支持 PNG 文件（.png），已阻止上传非 PNG 文件（${all[0]?.name || "未知文件"}）。`;
      return;
    }
    const ignored = all.length - 1;
    const multiNote = ignored > 0 ? `（共拖入 ${all.length} 个文件，仅读取第一张 PNG，已忽略其余 ${ignored} 个）` : "";
    await loadPng(pngs[0], multiNote);
  }
  /** @param {Event} event */
  async function uploadPng(event) {
    const input = /** @type {HTMLInputElement} */ (event.target);
    const files = Array.from(input.files || []);
    input.value = "";
    await handlePngFiles(files);
  }
  /** @param {DragEvent} event */
  async function dropPng(event) {
    state.pngDragActive = false;
    const files = Array.from(event.dataTransfer?.files || []);
    if (!files.length) return;
    await handlePngFiles(files);
  }
  function maskTarget() {
    return state.attachments.find((/** @type {any} */ item) => item.path === p.openai_mask_target && isImageFile(item));
  }
  function clearMask() {
    state.maskUpload = null;
    p.openai_mask_path = p.openai_mask_target = "";
  }
  function maskTargetChanged() {
    if (state.maskUpload && state.maskUpload.target !== maskTarget()) {
      p.openai_mask_target = state.maskUpload.target.path;
      state.error = "请先清除当前蒙版，再更换上传目标。";
    }
  }
  /** @param {File} file @param {any} target */
  async function startMask(file, target) {
    const sessionId = state.session.id;
    p.openai_mask_path = "";
    p.openai_mask_target = target.path;
    state.maskUpload = { name: file.name, file, target, status: "uploading", error: "" };
    const slot = state.maskUpload;
    const current = () => slot === state.maskUpload && sessionId === state.session.id && target === maskTarget();
    try {
      const [item] = await uploadFiles([file]);
      if (!current()) return;
      if (!item?.path?.trim()) throw new Error("未返回蒙版路径");
      p.openai_mask_path = item.path;
      state.maskUpload = null;
    } catch (error) {
      if (current()) Object.assign(slot, { status: "failed", error: String(error) });
    } finally {
      if (slot === state.maskUpload && !current()) state.maskUpload = null;
    }
  }
  function retryMask() {
    const slot = state.maskUpload;
    if (slot?.status === "failed" && slot.target === maskTarget()) return startMask(slot.file, slot.target);
  }
  /** @param {Event} event */
  async function uploadMask(event) {
    const input = /** @type {HTMLInputElement} */ (event.target);
    const file = input.files?.[0];
    input.value = "";
    if (!file || state.switching || openaiAdvancedLocked()) return;
    const target = maskTarget() || state.attachments.find(isImageFile);
    if (!target) { state.error = "请先添加目标参考图，再上传蒙版。"; return; }
    return startMask(file, target);
  }
  function applyPng() {
    if (state.pngBusy) return;
    if (!state.pngParams) { state.error = "先读取 PNG 参数"; return; }
    const hadOld = state.attachments.length;
    clearMask();
    applyParamSnapshot(state.pngParams);
    let refNote = "";
    const { restored, unconfirmedCount } = collectSelectedPngRefs();
    state.attachments = restored;
    if (restored.length) {
      refNote += `，已恢复 ${restored.length} 张参考图`;
      if (hadOld) refNote += `（替换原 ${hadOld} 个附件）`;
    } else if (hadOld) {
      refNote += `，已清空原有 ${hadOld} 个附件`;
    }
    if (unconfirmedCount) {
      refNote += `，有 ${unconfirmedCount} 张按名匹配的候选图待确认（未附带）`;
    }
    if (state.pngApplyRefs && state.pngMissingRefs.length) {
      refNote += `（${state.pngMissingRefs.length} 张原参考图已丢失未恢复）`;
    }
    scheduleCost();
    state.view = "chat"; state.status = `已应用 PNG 参数${refNote}（未发送，携带历史消息${state.includeHistory ? "已开启" : "已关闭"}）`;
    syncPromptHeights();
  }

  async function refreshQueue() {
    try { state.queueData = await api("/api/queue"); } catch (error) { state.error = String(error); }
  }
  async function addGroup() {
    if (state.queueBusy || !checkUploads("queue")) return;
    const mismatch = svc.mismatch(state.queueForm.model);
    if (mismatch) { state.error = mismatch; return; }
    if (!String(state.queueForm.image_size || "").trim()) { state.error = "请先重新选择有效尺寸后再保存任务组。"; return; }
    if (state.queueForm.queue_mode === "repeat" && !String(state.queueForm.prompt || "").trim()) { state.error = "请输入重复抽卡 Prompt"; return; }
    const list = state.queueAttachments, removeSent = submittedFiles(list);
    const prompt = queueRevision, prompts = promptsRevision;
    state.queueBusy = true;
    state.error = "";
    try {
      if (state.queueForm.queue_mode === "prompts" && !String(state.queueForm.prompts || "").trim()) { state.error = "多提示词任务包每行需要一条 Prompt"; return; }
      const result = await api("/api/queue/groups", "POST", {
        ...state.queueForm, params: { ...state.queueForm, model_name: state.queueForm.model },
        param_arrays: {
          image_size: state.queueForm.array_image_size, aspect_ratio: state.queueForm.array_aspect_ratio,
          nano_banana_thinking: state.queueForm.array_nano_banana_thinking,
        },
        prompt: state.queueForm.prompt, images: paths(state.queueAttachments),
        ...svc.request(provider(state.queueForm.model)),
      });
      state.queueData = result;
      if (list === state.queueAttachments) {
        if (prompt === queueRevision) state.queueForm.prompt = "";
        if (prompts === promptsRevision) state.queueForm.prompts = "";
        removeSent();
      }
      state.status = "已保存任务组，尚未发送。请选择已保存的任务组并核对服务地址。";
    } catch (error) { state.error = `保存任务组失败：${String(error)}`; }
    finally { state.queueBusy = false; }
  }
  /** @param {string} action */
  async function queueAction(action) {
    if (!state.selectedGroup) { state.error = "请先选择一个任务组"; return; }
    if (action === 'resume' && (!svc.group() || svc.stale())) { state.error = '任务组不存在或服务已更改，请重新保存任务组。'; return; }
    try {
      state.queueData = await api(`/api/queue/${encodeURIComponent(state.selectedGroup)}/action`, "POST",
        { action, concurrency: 1, ...(action === 'resume' ? svc.request(svc.owner()) : {}) });
      state.status = action === "resume" ? "已启动普通队列" : action === "abort"
        ? "已请求中止普通队列，已发出的请求可能仍在执行并计费。" : `队列操作：${action}`;
    } catch (error) { state.error = String(error); }
  }
  const batchSearchWarning = "NB3 Batch 尚未确认支持网页搜索或图片搜索。请使用普通队列，或关闭两项搜索后另存任务组。";
  /** @param {Record<string, any>} form */
  function hasBatchSearch(form) {
    return hasNano(form.model || form.model_name) && (toBool(form.enable_search) || toBool(form.nano_banana_search_images ?? form.search_images));
  }
  function selectedBatchHasSearch() {
    const group = state.queueData.groups.find((/** @type {any} */ g) => g.id === state.selectedGroup);
    return Boolean(group && (hasBatchSearch(group) || group.item_details?.some(hasBatchSearch)));
  }
  async function submitGroupBatch() {
    if (!state.selectedGroup || !svc.group()) { state.error = "请先选择一个已保存的任务组"; return; }
    if (svc.stale() || svc.custom(svc.owner())) { state.error = '服务已更改或当前使用自定义服务，不能提交 Batch。'; return; }
    if (selectedBatchHasSearch()) { state.error = batchSearchWarning; return; }
    try {
      const result = await api(`/api/queue/${encodeURIComponent(state.selectedGroup)}/batch`, "POST",
        svc.keys(svc.owner()));
      state.queueData = result; state.status = result.message;
    } catch (error) { state.error = `Batch 提交失败：${String(error)}`; }
  }
  // Keep the unacknowledged intent in memory only, without API keys.
  let pendingBackground = { snapshot: "", id: "" };
  function backgroundSnapshot() {
    return JSON.stringify([state.taskForm, paths(state.taskAttachments)]);
  }
  async function submitBackground() {
    if (state.backgroundBusy || !checkUploads("task")) return;
    const route = generationRoute(true);
    if (route.error) { state.error = route.error; return; }
    const taskForm = state.taskForm;
    if (!String(taskForm.image_size || "").trim()) { state.error = "请先重新选择有效尺寸后再提交 Background。"; return; }
    if (!String(taskForm.prompt || "").trim()) { state.error = "请输入 Background Prompt"; return; }
    state.backgroundBusy = true;
    state.error = state.status = "";
    try {
      const snapshot = backgroundSnapshot(), list = state.taskAttachments;
      if (snapshot !== pendingBackground.snapshot) {
        const id = crypto.randomUUID?.() || Array.from(crypto.getRandomValues(new Uint8Array(16)), b => b.toString(16).padStart(2, "0")).join("");
        pendingBackground = { snapshot, id };
      }
      const params = { ...taskForm, model_name: taskForm.model };
      delete params.model;
      const result = await api("/api/tasks/background", "POST", {
        operation_id: pendingBackground.id, params, prompt: taskForm.prompt, images: paths(state.taskAttachments),
        ...svc.keys(provider(taskForm.model)),
      });
      state.status = result.message;
      pendingBackground = { snapshot: "", id: "" };
      if (list === state.taskAttachments && snapshot === backgroundSnapshot()) {
        state.taskForm.prompt = "";
        state.taskAttachments = [];
      }
    } catch (error) { state.error = `后台提交失败：${String(error)}`; }
    finally { state.backgroundBusy = false; }
  }
  async function applyPngToQueue() {
    if (state.pngBusy) return;
    if (!state.pngParams) { state.error = "先读取 PNG 参数"; return; }
    const hadOld = state.queueAttachments.length;
    const src = state.pngParams;
    const target = state.queueForm;
    if (src.model_name) target.model = src.model_name;
    target.nano_banana_task = src.nano_banana_task || "GENERATE";
    target.nano_banana_background = src.nano_banana_background || "AUTO";
    target.nano_banana_thinking = src.nano_banana_thinking || "MINIMAL";
    target.nano_banana_search_images = toBool(src.nano_banana_search_images, false);
    target.enable_search = toBool(src.enable_search, false);
    target.save_png_parameters = toBool(src.save_png_parameters, true);
    target.system_instruction = String(src.system_instruction ?? "");
    target.temperature = src.temperature ?? "0.9";
    target.top_p = src.top_p ?? "0.95";
    target.top_k = src.top_k ?? "40";
    target.max_output_tokens = src.max_output_tokens ?? "8192";
    if (src.aspect_ratio !== undefined) target.aspect_ratio = src.aspect_ratio;
    if (src.image_size !== undefined) {
      const raw = String(src.image_size ?? "").trim();
      target.image_size = normalizeNb3CustomSize(raw) || raw;
    }
    const mapped = openaiSettings(src);
    Object.assign(target, { openai_quality: mapped.openai_quality, openai_format: "png",
      openai_compression: "", openai_background: "auto", openai_n: 1, openai_mask_path: "", openai_mask_target: "" });
    target.array_image_size = ""; target.array_aspect_ratio = ""; target.array_nano_banana_thinking = "";
    target.prompt = String(src.prompt ?? "");
    target.prompts = "";
    target.queue_mode = "repeat"; target.count = 1; target.strategy = "仅参数变化";
    let refNote = "";
    const { restored, unconfirmedCount } = collectSelectedPngRefs();
    state.queueAttachments = restored;
    if (restored.length) {
      refNote += `，已恢复 ${restored.length} 张参考图`;
      if (hadOld) refNote += `（替换原 ${hadOld} 个队列附件）`;
    } else if (hadOld) {
      refNote += `，已清空原有 ${hadOld} 个队列附件`;
    }
    if (unconfirmedCount) {
      refNote += `，有 ${unconfirmedCount} 张按名匹配的候选图待确认（未附带）`;
    }
    if (state.pngApplyRefs && state.pngMissingRefs.length) {
      refNote += `（${state.pngMissingRefs.length} 张原参考图已丢失未恢复）`;
    }
    state.view = "queue";
    state.status = `已把 PNG 参数应用到智能队列表单${refNote}；尚未保存或发送。`;
    syncPromptHeights();
  }
  async function resumePending() {
    try {
      const result = await api("/api/tasks/resume", "POST", svc.keys());
      state.status = result.message;
      state.startup = result.startup ?? "";
    }
    catch (error) { state.error = String(error); }
  }
  async function manualQuery() {
    try {
      const result = await api("/api/tasks/query", "POST", { ...state.manual, ...svc.keys(state.manual.provider) });
      state.status = result.message;
      const current = state.tasks.find((/** @type {any} */ job) => job.id === result.job?.id);
      if (current && result.job.local_verified && current.updated_at === result.job.updated_at) {
        Object.assign(current, result.job);
      }
    }
    catch (error) { state.error = String(error); }
  }
  /** @param {Record<string, any>} job */
  async function stopTask(job) {
    if (!window.confirm("只停止本地查询，不会取消远端任务；远端可能仍运行并计费。继续？")) return;
    try {
      const result = await api(`/api/tasks/${encodeURIComponent(job.id)}/stop`, "POST", {});
      state.status = result.message;
    } catch (error) { state.error = String(error); }
  }
  /** @param {Record<string, any>} job */
  async function resumeStopped(job) {
    try {
      const result = await api(`/api/tasks/${encodeURIComponent(job.id)}/resume-stopped`, "POST",
        svc.keys());
      state.status = result.message;
      if (state.session.id) await loadSession();
    } catch (error) { state.error = String(error); }
  }
  /** @param {string} jobId */
  async function resumeStoppedById(jobId) {
    if (!jobId) return;
    await resumeStopped({ id: jobId });
  }
  /** @param {Event} event */
  async function uploadGif(event) {
    const input = /** @type {HTMLInputElement} */ (event.target);
    try {
      const files = await uploadFiles(Array.from(input.files || []).slice(0, 1));
      if (files[0]) {
        state.gifForm.path = files[0].path;
        state.gifForm.name = files[0].name;
        state.gifForm.url = files[0].url;
        state.gifForm.result = null;
      }
    } catch (error) { state.error = `上传精灵图失败：${String(error)}`; }
    input.value = "";
  }
  /** @param {DragEvent} event */
  async function dropGif(event) {
    const files = Array.from(event.dataTransfer?.files || []).slice(0, 1);
    if (!files.length) return;
    try {
      const uploaded = await uploadFiles(files);
      if (uploaded[0]) {
        state.gifForm.path = uploaded[0].path;
        state.gifForm.name = uploaded[0].name;
        state.gifForm.url = uploaded[0].url;
        state.gifForm.result = null;
      }
    } catch (error) { state.error = `拖放精灵图失败：${String(error)}`; }
  }
  function syncGifFromFps() {
    const fps = Number(state.gifForm.fps);
    if (fps > 0) state.gifForm.duration = Math.max(10, Math.round(1000 / fps));
  }
  function syncGifFromDuration() {
    const dur = Number(state.gifForm.duration);
    if (dur > 0) state.gifForm.fps = Math.round((1000 / dur) * 100) / 100;
  }
  async function convertGif() {
    if (!state.gifForm.path) { state.error = "请先上传精灵图（Sprite Sheet）"; return; }
    state.gifForm.busy = true; state.error = "";
    try {
      const res = await api("/api/plugins/gif/convert", "POST", {
        path: state.gifForm.path, rows: Number(state.gifForm.rows), cols: Number(state.gifForm.cols),
        duration: Number(state.gifForm.duration), loop: Boolean(state.gifForm.loop),
      });
      state.gifForm.result = res;
      const actualMs = res.actual_duration ?? res.duration;
      const actualFps = res.actual_fps ?? Number((1000 / (actualMs || 100)).toFixed(2));
      const roundNote = res.duration_rounded ? `，已由请求 ${res.requested_duration} ms 取整` : "";
      state.status = `GIF 已生成：${res.filename}（${res.frames} 帧，${res.frame_width}×${res.frame_height}，实际 ${actualMs} ms / ${actualFps} FPS${roundNote}）`;
    } catch (error) { state.error = `GIF 转换失败：${String(error)}`; }
    state.gifForm.busy = false;
  }
  async function refreshPngOpt() {
    try { state.pngOpt = await api("/api/plugins/png-optimizer/status"); }
    catch (error) { state.error = String(error); }
  }
  async function startPngOpt() {
    state.error = "";
    try {
      state.pngOpt = await api("/api/plugins/png-optimizer/start", "POST", { ...state.pngOptForm });
      state.status = "已手动启动 PNG 无损优化任务（仅无损压缩 IDAT，保留 PNG 元数据）。";
    } catch (error) { state.error = `启动失败：${String(error)}`; }
  }
  async function stopPngOpt() {
    try {
      state.pngOpt = await api("/api/plugins/png-optimizer/stop", "POST", {});
      state.status = "已请求终止本轮 PNG 优化；当前正在处理的图片安全完成后停止。";
    } catch (error) { state.error = String(error); }
  }
  function statusLabel(value) {
    const labels = { creating: "提交结果未知", queued: "等待排队", pending: "等待排队", submitted: "已提交／等待查询", running: "处理中", in_progress: "处理中", validating: "校验批次", finalizing: "整理结果", cancelling: "正在取消", requires_action: "需要客户端动作", completed: "已完成", succeeded: "已完成", partial: "部分完成", failed: "失败", missing: "缺失", paused_local: "本地已暂停查询", cancelled: "已取消", canceled: "已取消", expired: "已过期", incomplete: "不完整", unknown: "状态未知", batch_submitted: "已提交 Batch", batch_submitting: "正在提交 Batch" };
    return labels[String(value || "").toLowerCase()] || value || "—";
  }
  /** @param {string|null|undefined} iso */
  function formatLocalTime(iso) {
    const raw = String(iso || "").trim();
    if (!raw) return "";
    const date = new Date(raw);
    if (Number.isNaN(date.getTime())) return raw;
    const pad = (/** @type {number} */ n) => String(n).padStart(2, "0");
    return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(date.getHours())}:${pad(date.getMinutes())}:${pad(date.getSeconds())}`;
  }
  /** @param {Record<string, any>} g */
  function nextCheckLabel(g) {
    const status = String(g?.batch_job_status || "").toLowerCase();
    const nextAt = Number(g?.batch_next_check_at || 0);
    if (!["creating", "submitted", "running"].includes(status) || !Number.isFinite(nextAt) || nextAt <= 0) return "";
    const remaining = Math.max(0, Math.round(nextAt - state.nowSec));
    return remaining > 0 ? `约 ${remaining} 秒后查询` : "即将查询";
  }

  watch(() => [p.model_name, state.request_mode], () => {
    if (provider() !== "OpenAI" || openaiAdvancedLocked()) clearMask();
  }, { flush: "sync" });
  watch(() => [p.model_name, p.image_size, p.aspect_ratio, p.openai_n, p.openai_quality, state.request_mode,
    p.enable_search, p.nano_banana_search_images, state.taskForm.enable_search, state.taskForm.nano_banana_search_images,
    state.googleKey.trim() !== "", paths(state.attachments).join("\n"), paths(state.taskAttachments).join("\n"),
    p.openai_format, p.openai_background, p.openai_compression, p.openai_mask_path,
    p.nano_banana_task, state.queueForm.nano_banana_task, state.taskForm.nano_banana_task,
    state.includeHistory, state.view, state.boot?.services, state.selectedGroup, state.taskForm.model, state.taskForm.image_size,
    state.queueForm.model, state.queueForm.image_size, state.queueForm.aspect_ratio,
    state.taskForm.aspect_ratio, state.taskForm.openai_quality, state.taskForm.openai_n], () => {
    if (!state.boot) return;
    /** @param {Record<string, any>} form @param {string} model @param {string} task @param {string[]} choices @param {string} label */
    const reconcileSize = (form, model, task, choices, label) => {
      const raw = String(form.image_size ?? "").trim();
      if (!raw) return;
      if (isCustomSizePattern(raw)) {
        const norm = normalizeNb3CustomSize(raw);
        if (model === "gemini-nano-banana-3" && String(task || "GENERATE").toUpperCase() === "GENERATE" && norm) {
          if (form.image_size !== norm) form.image_size = norm;
          return;
        }
        form.image_size = "";
        state.error = `${label}自定义尺寸 ${raw} 不适用于当前模型/任务（${model} · ${task || "GENERATE"}）；已清空尺寸，请重新选择有效尺寸。`;
        return;
      }
      if (!choices.includes(form.image_size)) form.image_size = choices[0] || "1K";
    };
    reconcileAspect(p, aspectChoices());
    reconcileSize(p, p.model_name, p.nano_banana_task, sizeChoices(), "主页面");
    const q = state.queueForm;
    reconcileAspect(q, queueAspectChoices());
    reconcileSize(q, q.model, q.nano_banana_task, queueSizeChoices(), "智能队列");
    const t = state.taskForm;
    reconcileAspect(t, taskAspectChoices());
    reconcileSize(t, t.model, t.nano_banana_task, taskSizeChoices(), "Background ");
    if (!openaiQualityChoices(p.model_name).includes(p.openai_quality)) p.openai_quality = "auto";
    if (!openaiQualityChoices(q.model).includes(q.openai_quality)) q.openai_quality = "auto";
    if (!openaiQualityChoices(t.model).includes(t.openai_quality)) t.openai_quality = "auto";
    if (provider() === "OpenAI" && state.request_mode !== "auto") {
      const incompatible = p.openai_format !== "png" || p.openai_background !== "auto" ||
        p.openai_n !== 1 || p.openai_compression !== "" || p.openai_mask_path || p.openai_mask_target;
      if (incompatible) {
        p.openai_format = "png"; p.openai_background = "auto"; p.openai_n = 1; p.openai_compression = "";
        p.openai_mask_path = ""; p.openai_mask_target = "";
        state.status = "该发送方式只支持 quality + PNG + 1 张；WebP/压缩/透明/多张/蒙版已重置为兼容值，未发送。";
      }
    }
    if (provider(q.model) === "OpenAI") {
      if (q.openai_format !== "png") q.openai_format = "png";
      if (q.openai_background !== "auto") q.openai_background = "auto";
      if (q.openai_n !== 1) q.openai_n = 1;
      if (q.openai_compression !== "") q.openai_compression = "";
      if (q.openai_mask_path) q.openai_mask_path = "";
    }
    if (provider() !== "OpenAI" && (p.openai_mask_path || p.openai_mask_target)) {
      p.openai_mask_path = ""; p.openai_mask_target = "";
    }
    scheduleCost();
  });
  watch(() => state.queueData.groups, () => { if (state.view === "queue") scheduleCost(); }, { deep: true });

  /** @param {Record<string,any>} form @param {string[]} choices */
  function reconcileAspect(form, choices) {
    if (!choices.length || choices.includes(form.aspect_ratio)) return;
    const key = String(form.aspect_ratio || '').split(/\s/)[0];
    const auto = key.startsWith('自动') || key === 'auto';
    form.aspect_ratio = choices.find(a => auto ? a.startsWith('自动') || a === 'auto' : a.split(' ')[0] === key)
      || choices.find(a => a.startsWith('16:9')) || choices[0];
  }
  /** @param {Record<string,any>} form */
  function fixedAspect(form) {
    if (!hasNano(form.model || form.model_name)) return '';
    if (['MASK_EDIT','UPSCALE'].includes(form.nano_banana_task)) return '跟随原图比例';
    return normalizeNb3CustomSize(form.image_size) ? `自定义 · ${form.image_size}` : '';
  }
  /** @param {Record<string,any>} form */
  function autoPixels(form) {
    return provider(form.model || form.model_name) === 'OpenAI' && form.aspect_ratio === 'auto';
  }
  /** @param {Record<string,any>} form @param {string} value */
  function aspectLabel(form, value) {
    const model = form.model || form.model_name;
    const fixed = fixedAspect(form);
    if (fixed) return fixed;
    if (value === 'auto') return '自动 · 由 GPT 决定像素和比例';
    if (!value || value.startsWith('自动')) return '自动 · 由模型根据输入决定比例';
    const label = value.replace(/\s+\d+[×x]\d+$/, '');
    const profile = svc.profile(provider(model));
    if (profile?.custom && profile.protocol === 'grsai' && (provider(model) === 'Google' ||
        ['gpt-image-2','gpt-image-2.5','gpt-image-2.6'].includes(profile.model))) return `${label} · 由服务商定像素`;
    const dims = state.boot?.dimensions?.[model]?.[form.image_size]?.[label.split(' ')[0]];
    return dims ? `${label} · ${provider(model)==='Google' ? '参考 ' : ''}${dims.replace('x','×')}` : label;
  }
  /** @param {string} model */
  function modelAspectChoices(model) {
    if (!state.boot) return [];
    let list = state.boot.aspects || [];
    if (provider(model) === "OpenAI") list = list.filter((/** @type {string} */ item) => {
      const ratio = String(item).match(/\d+\s*:\s*\d+/)?.[0] || "1:1";
      const [a, b] = ratio.split(":").map(Number);
      return Math.max(a, b) / Math.min(a, b) <= 3;
    });
    if (provider(model) === 'OpenAI') return [...list, 'auto'];
    if (['gemini-2.5-flash-image','gemini-3.1-flash-lite-image','gemini-3-pro-image','gemini-3-pro-image-preview'].includes(model)) {
      list = list.filter((/** @type {string} */ a) => !/^(?:1:4|4:1|1:8|8:1)\b/.test(a));
    }
    return model === 'gemini-nano-banana-3' || state.boot.image_models?.includes(model)
      ? ['自动（根据参考图）', ...list] : list;
  }
  /** @param {string} model @param {string} [task] @param {string} [currentSize] */
  function modelSizeChoices(model, task = "GENERATE", currentSize = "") {
    if (!state.boot) return ["1K"];
    if (model === "gemini-nano-banana-3") {
      const t = String(task || "GENERATE").toUpperCase();
      if (t === "UPSCALE") return ["2K", "4K", "8K"];
      if (t === "SVG_LAYERING") return ["1K", "2K"];
      const base = [...(state.boot.sizes || ["1K", "2K", "4K", "8K"])];
      const custom = normalizeNb3CustomSize(currentSize);
      if (custom && !base.includes(custom)) base.push(custom);
      return base;
    }
    if (model === 'gemini-3.1-flash-lite-image' || model === 'gemini-2.5-flash-image') return ['1K'];
    return ["1K", "2K", "4K"];
  }
  function aspectChoices() { return modelAspectChoices(p.model_name); }
  function sizeChoices() { return modelSizeChoices(p.model_name, p.nano_banana_task, p.image_size); }
  function queueAspectChoices() { return modelAspectChoices(state.queueForm.model); }
  function queueSizeChoices() { return modelSizeChoices(state.queueForm.model, state.queueForm.nano_banana_task, state.queueForm.image_size); }
  function taskAspectChoices() { return modelAspectChoices(state.taskForm.model); }
  function taskSizeChoices() { return modelSizeChoices(state.taskForm.model, state.taskForm.nano_banana_task, state.taskForm.image_size); }
  /** @param {string} model */
  function openaiQualityChoices(model) {
    return /2\.(?:5|6)/.test(model) ? ["auto", "low", "medium", "high", "xhigh", "max"]
      : ["auto", "low", "medium", "high"];
  }
  function unfinishedRemoteOptions() {
    return state.tasks.filter((/** @type {any} */ job) => job.remote_id && !["completed", "failed", "cancelled", "expired", "incomplete", "partial", "unknown"].includes(job.status));
  }
  /** @param {Record<string, any>} item */
  function itemOptionSummary(item) {
    if (item.provider === "OpenAI") {
      return [`质量 ${item.quality}`, `格式 ${item.format}`, `背景 ${item.background}`,
        item.compression !== "" && item.compression != null ? `压缩 ${item.compression}%` : "",
        `${item.n} 张`].filter(Boolean).join(" · ");
    }
    const parts = [`尺寸 ${item.image_size}`, `比例 ${item.aspect_ratio}`];
    if (item.model === "gemini-nano-banana-3") {
      if (item.task) parts.push(`任务 ${item.task}`);
      if (item.nb3_background) parts.push(`背景 ${item.nb3_background}`);
      if (item.thinking) parts.push(`思考 ${item.thinking}`);
      if (item.search_images) parts.push("图搜开");
      if (item.enable_search) parts.push("Google Search 开");
    } else if (item.enable_search) {
      parts.push("Google Search 开");
    }
    return parts.join(" · ");
  }
  /** @param {Record<string, any>} g */
  function groupParamSummary(g) {
    const parts = [g.model || "—", `尺寸 ${g.image_size || "—"}`, `比例 ${g.aspect_ratio || "—"}`];
    if (g.model === "gemini-nano-banana-3") {
      if (g.nano_banana_task) parts.push(`任务 ${g.nano_banana_task}`);
      if (g.nano_banana_background) parts.push(`背景 ${g.nano_banana_background}`);
      if (g.nano_banana_thinking) parts.push(`思考 ${g.nano_banana_thinking}`);
      if (g.nano_banana_search_images) parts.push("图搜开");
      if (g.enable_search) parts.push("Google Search 开");
    } else if (g.provider === "OpenAI") {
      if (g.openai_quality) parts.push(`质量 ${g.openai_quality}`);
    } else if (g.enable_search) {
      parts.push("Google Search 开");
    }
    if (g.queue_mode === "repeat" && g.strategy) parts.push(`策略 ${g.strategy}`);
    return parts.join(" · ");
  }
  /** @param {Record<string, any>} item @param {Record<string, any>} [group] */
  function itemPriceLabel(item, group = item) {
    if (group.service_revision && group.service_revision !== 'official') return '普通队列 · 以第三方账单为准';
    const std = item.standard_estimate_usd == null ? "待核算" : `≈ $${Number(item.standard_estimate_usd).toFixed(4)}`;
    const batch = item.estimate_usd == null ? "待核算" : `≈ $${Number(item.estimate_usd).toFixed(4)}`;
    return `普通 ${std} / Batch ${batch}`;
  }
  function openaiAdvancedLocked() {
    return provider() === "OpenAI" && state.request_mode !== "auto";
  }

  return {
    state, init, send, requestProgress, jobProgress, newConversation, loadSession, connectEvents, upload, removeAttachment, readPng, uploadPng, dropPng, applyPng,
    selectPngRefCandidate, pngReadyRefCount, pngPendingConfirmCount, formatBytes,
    hasBatchSearch, selectedBatchHasSearch, batchSearchWarning, svc, applyServiceModel,
    drop, autoGrow, attachmentList, isImageFile, applyPngToQueue, uploadMask, savePreset, loadPreset, deletePreset,
    uploadsBlocked, retryAttachment, retryMask, clearMask, maskTargetChanged, applyCustomSize,
    loadLastParams, loadLastParamsToQueue, loadLastParamsToTask, toggleAutoLoadLast,
    addGroup, refreshQueue, queueAction, submitGroupBatch, submitBackground, resumePending, manualQuery, stopTask, resumeStopped, resumeStoppedById,
    uploadGif, dropGif, syncGifFromFps, syncGifFromDuration, convertGif, refreshPngOpt, startPngOpt, stopPngOpt,
    statusLabel, provider, hasNano, assetUrl, refreshCost, aspectChoices, sizeChoices, aspectLabel, fixedAspect, autoPixels,
    queueAspectChoices, queueSizeChoices, taskAspectChoices, taskSizeChoices, unfinishedRemoteOptions,
    openaiQualityChoices, openaiAdvancedLocked, itemOptionSummary, itemPriceLabel, groupParamSummary, isCustomSizePattern,
    formatLocalTime, nextCheckLabel,
  };
}
