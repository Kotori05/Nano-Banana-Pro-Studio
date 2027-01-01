# Nano Banana Pro Studio 中文指南

**3.0.1** · [首页](README.md) · [English](README.en-US.md) · [发行说明](docs/RELEASE.md)

默认工作台使用 FastAPI 和 Vue 3，浏览器直接加载本机资源。生成和编辑图片需要访问相应供应商，可能产生费用。可先在本机试用队列草稿、PNG 参数读取、GIF 工具和 PNG 无损优化。

## 安装与启动

本版面向 Windows x64 和 Python 3.10，内置 Windows 版 OxiPNG。Linux 和 macOS 尚未验证。首次安装时，将发行包解压到可写目录，在 `launch.py` 所在目录打开 PowerShell。

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -c requirements-win-py310.lock.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe launch.py
```

如果没有 `py`，可用指向 Python 3.10 的 `python` 替换第一行的 `py -3.10`。再次使用时只需运行最后一行。打开终端显示的地址，默认从 `127.0.0.1:7860` 开始寻找空闲端口。无需 Node.js 或 npm。请安装完整依赖，Web 版的附件校验也会加载 Gradio 相关模块。

在终端按 Ctrl+C 停止服务。需要旧界面时，停止当前实例后执行 `.\.venv\Scripts\python.exe launch.py --legacy-gradio`。每个状态目录同时只运行一个实例。升级前请按[备份与回滚步骤](docs/WEB-REBUILD.md)保存数据。

推荐使用已验证的锁定版本。仅在自行测试其他依赖组合时省略 `-c requirements-win-py310.lock.txt`。

## 配置凭据

点击左下角 **服务设置**。两张卡片可独立选官方、通用兼容或 Grsai。选择官方模型并输入 Key 后先点「只读预检测」，确认后点击「保存明文 TXT 并启用官方」。这会覆盖项目根目录对应 TXT，切勿上传或共享。通用兼容可填写自己的 HTTPS 网关和任意对应远端模型名。自定义服务只支持 Web 即时生成和普通队列。请阅读[图文设置指南](docs/操作指南.md#服务设置与预检测)。

在主页面选择模型，展开「设置」填写对应的 API Key，队列和后台任务也会用到它。也可以在启动前配置以下凭据。密钥文本文件放在项目根目录，内容为不带引号的密钥。

| 用途 | 可选凭据 |
|---|---|
| Google Gemini Developer API | 环境变量 `GEMINI_API_KEY`、`GOOGLE_API_KEY` 或 `GOOGLE_CLOUD_API_KEY`，或文件 `GOOGLE_CLOUD_API_KEY.txt` |
| Vertex AI 即时生成 | 启用 Vertex AI API，使用含 `project_id` 的服务账号文件 `GOOGLE_CLOUD_API_KEY.json`。NB3 自定义尺寸需要 Vertex，可与 Google API Key 共存 |
| OpenAI GPT Image | 环境变量 `OPENAI_API_KEY` 或文件 `OPENAI_API_KEY.txt`，无需 Google 凭据 |

Google Background 和 Batch 需要 Developer API Key，单独提供 Vertex 服务账号无法提交。模型列表反映客户端可选项，实际可用性、配额与价格取决于供应商和账号。

## 首次生成与编辑

1. 默认模型为 Nano Banana 3，任务 `GENERATE`，比例 `16:9`，尺寸 `8K`。试用时可先选较小尺寸并核对预估费用。可拖入多张参考图，发送前逐张检查。
2. 默认关闭「携带历史消息」。要在同一会话中接着修改上一张图，先勾选该项。历史内容也可能随请求发出，显式 Background 不支持此选项。
3. 选择「自动」后，符合条件的独立 NB3 请求进入服务端后台。搜索、视频、遮罩编辑、超分辨率和分层 SVG 等走即时路径。OpenAI 默认直连 Images。切换发送方式后，重新检查尺寸、格式和附件。
4. 在当前会话查看结果并下载 `chat.md`。图片保存在 `outputs/`，会话和队列日志在 `exports/`。「读取上次参数」只回填表单。预设保存在当前浏览器中，端口改变后可能看不到原预设。

### 图像选项

- NB3 常规生成可选 `1K / 2K / 4K / 8K`、透明背景和思考级别。网页搜索与图片搜索仅用于常规生成。
- 配置 Vertex 项目并重启，在主页面选择「自动」、Nano Banana 3 和 `GENERATE`，在「自定义像素尺寸」输入 `1920x1080`，点击「应用尺寸」并核对尺寸下拉框。总像素允许 512² 至 2048²，宽高比允许 1:8 至 8:1。应用尺寸不会发送请求。
- NB3 遮罩编辑先上传底图，再上传同尺寸的黑白 PNG，白色为编辑区。超分辨率使用静态源图。需要分层、分割、深度或法线输出时选择对应任务。
- GPT Image 参考图编辑使用 Images 编辑接口。蒙版需绑定本次上传的目标图，确保尺寸一致并具有透明区域。Background 和 Batch 每项固定一张 PNG，使用蒙版或其他格式时请用即时编辑。

## 多项生成和恢复

在「智能队列」中，单提示词模式会保留换行，默认只生成一次。多提示词任务包按行拆分，每条一次。保存后手动选中任务组，核对项数、参考图和费用，再选择「启动普通队列」或「提交所选任务组为 Batch」。Web 普通队列默认串行，页面没有并发调节项。

重启后可确认恢复有远端 ID 的未完成任务。遇到提交超时，先检查任务列表、控制台和供应商记录，避免重复付费。「停止本地查询」后远端仍可能继续执行。详见[后台任务与计费](docs/ASYNC-BILLING.md)。

请勿分享凭据文件或状态库。提示词、图片、PNG 元数据、日志和上次参数可能包含私人信息，分享前请检查。更多操作见 [Web 工作台手册](docs/WEB-REBUILD.md)。
