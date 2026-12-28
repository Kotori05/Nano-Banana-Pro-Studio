// @ts-check
/** @typedef {Record<string, any>} JsonObject */
/** @typedef {{path:string,name:string,url:string}} UploadedFile */

/**
 * @param {string} url
 * @param {string} [method]
 * @param {JsonObject} [body]
 * @returns {Promise<any>}
 */
export async function api(url, method = "GET", body) {
  const options = { method, headers: {} };
  if (body !== undefined) {
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(body);
  }
  const response = await fetch(url, options);
  const data = await response.json().catch(() => { throw new Error(`HTTP ${response.status} 响应不是 JSON`); });
  if (!response.ok) {
    const detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail || data);
    throw Object.assign(new Error(detail || `HTTP ${response.status}`), { status: response.status });
  }
  return data;
}

/**
 * 上传本地参考图，返回后端可验证的相对路径。
 * @param {File[]} files
 * @returns {Promise<UploadedFile[]>}
 */
export async function uploadFiles(files) {
  if (!files.length) return [];
  const form = new FormData();
  for (const file of files) form.append("files", file, file.name);
  const response = await fetch("/api/uploads", { method: "POST", body: form });
  const data = await response.json();
  if (!response.ok) throw new Error(data.detail || `HTTP ${response.status}`);
  return data.files;
}

/** @param {string} path */
export function assetUrl(path) {
  return "/api/asset?path=" + encodeURIComponent(String(path || "").replaceAll("\\", "/"));
}

/** @param {string} text */
export function plainLedger(text) {
  return String(text || "").replaceAll("**", "").replace(/\n\n+/g, "\n");
}
