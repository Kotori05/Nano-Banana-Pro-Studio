# Nano Banana Pro Studio user guide

**3.0.1** · [Home](README.md) · [中文](README.zh-CN.md) · [Release notes](docs/RELEASE.md)

The default FastAPI and Vue 3 workbench serves its frontend locally. Image generation and editing send prompts and selected inputs to your provider and may incur charges. Try saving a queue draft, reading PNG metadata, making a GIF or optimizing PNGs locally before using a paid API.

## Install and run

This release targets Windows x64 with Python 3.10 and bundles the Windows build of OxiPNG. Linux and macOS have not been verified. For a new installation, extract the archive to a writable directory and open PowerShell in the folder containing `launch.py`.

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -c requirements-win-py310.lock.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe launch.py
```

If `py` is unavailable, replace `py -3.10` in the first command with `python` pointing to Python 3.10. On subsequent launches run only the last command. Open the address printed in the terminal. The launcher looks for a free port starting at `127.0.0.1:7860`. No Node.js or npm build is needed. Install all Python dependencies because Web attachment validation also loads Gradio modules.

Stop the service with Ctrl+C before using `.\.venv\Scripts\python.exe launch.py --legacy-gradio` to open the legacy UI. Run only one instance per state directory. Before upgrading, stop the old service and back up `%LOCALAPPDATA%\BananaStudio` or the directory set by `BANANA_STUDIO_STATE_DIR`, together with `uploads/`, `outputs/`, `exports/`, configuration, credentials and `last_params.json`. Keep the old program and its matching backup together for rollback.

Use the tested constraints above for regular installations. Omit `-c requirements-win-py310.lock.txt` only to test alternative dependency versions.

## Choose credentials

Open **服务设置** at the bottom left. Choose a mode independently for Google and OpenAI. Official mode checks the selected model before you can explicitly overwrite the corresponding plaintext TXT in the project root. Keep these files private. Compatible mode accepts a custom HTTPS base URL, a dedicated key and a remote model name for Gemini generateContent or OpenAI Images. Grsai has a separate adapter. Custom services support direct generation and regular queues only. Windows encrypts custom credentials with current-user DPAPI. Read-only checks never generate an image and cannot guarantee paid access. [Illustrated guide](docs/操作指南.md)

Select a model and open Settings (设置) on the main page to enter the corresponding API key. The queue and background tasks can use it too. Alternatively, configure credentials before starting the service. Store key text files in the project root as plain text without quotes.

| Provider | Credential options |
|---|---|
| Gemini Developer API | Set `GEMINI_API_KEY`, `GOOGLE_API_KEY` or `GOOGLE_CLOUD_API_KEY`, or use `GOOGLE_CLOUD_API_KEY.txt`. |
| Vertex AI direct generation | Enable the Vertex AI API and supply `GOOGLE_CLOUD_API_KEY.json` with a service account and `project_id`. Custom NB3 dimensions require Vertex credentials, which can coexist with a Google API key. |
| OpenAI GPT Image | Set `OPENAI_API_KEY` or use `OPENAI_API_KEY.txt`. No Google credentials are required. |

Google Background and Batch require a Developer API key. A Vertex service account alone is insufficient. Model availability, quotas and charges depend on the provider and your account.

## Generate and edit an image

1. The initial settings are Nano Banana 3, `GENERATE`, `16:9` and `8K`. Consider a smaller size for a trial and check the estimate. Drag in reference images and review the thumbnails.
2. History is off by default. Enable 携带历史消息 to continue editing in the same conversation. Earlier content may be sent with your request. Explicit Background mode does not accept conversation history.
3. Auto sends eligible standalone NB3 requests to Background. Search, video, mask edits, upscaling and layered SVG use direct requests. OpenAI uses the Images API by default. Recheck size, format and attachments after changing modes.
4. Review the result in the conversation and download `chat.md`. Images go to `outputs/` and conversation and queue logs to `exports/`. Reading the last parameters only fills the form. Presets are stored in the browser and may be unavailable on another port.

### Image options

- NB3 generation offers `1K / 2K / 4K / 8K`, transparency and thinking levels. Use web or image search only with `GENERATE`.
- After configuring a Vertex project, restart Studio. On the main page select Auto, Nano Banana 3 and `GENERATE`. Enter `1920x1080` in 自定义像素尺寸 and click 应用尺寸. Check the size selector before sending. Total pixel count must be between 512² and 2048² and the aspect ratio between 1:8 and 8:1.
- For an NB3 mask edit, upload the source first and a matching black-and-white PNG second. White marks the editable area. Use a still image for upscaling. Choose a dedicated task for layers, segmentation, depth or surface normals.
- GPT Image uses Images edits for references. Bind a mask to a newly uploaded target with matching dimensions and include a transparent area in the mask. Use direct editing for masks and other formats. Background and Batch each produce one PNG per item.

## Queue and recovery

In 智能队列, the single-prompt mode preserves line breaks and defaults to one run. The prompt package runs each nonempty line once. Save the draft, select it explicitly and review the item count, references and cost. Choose 启动普通队列 for regular execution or 提交所选任务组为 Batch for a provider batch. The Web queue runs serially by default and has no concurrency control in the UI. OpenAI Batch accepts text-only prompts. NB3 Batch requires `GENERATE` with search disabled.

After restarting, confirm recovery of unfinished jobs with remote IDs. If submission times out, check the task list, console and provider records before sending again. Stopping local polling leaves the remote job running and charges may still apply. Use the manual query panel with the original provider, mode and remote ID to check or retrieve missing files. Estimates exclude some charges. Check the provider invoice for the final amount.

Keep credentials and the task database private. Review prompts, images, PNG metadata, logs and saved parameters before sharing. Detailed guides in Chinese cover [the Web workbench](docs/WEB-REBUILD.md) and [background tasks and billing](docs/ASYNC-BILLING.md).
