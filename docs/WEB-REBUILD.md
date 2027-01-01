# Web 工作台使用与升级手册

**3.0.0** · [安装与凭据](../README.zh-CN.md) · [English](../README.en-US.md) · [后台任务与计费](ASYNC-BILLING.md) · [发行说明](RELEASE.md)

左下角新增[服务设置与预检测](操作指南.md#服务设置与预检测)。自定义地址按服务类别单独启用，只支持 Web 主页面即时生成与普通队列。升级时请单独保护官方 TXT 及状态目录下的 `service_settings.dpapi`。后者绑定 Windows 用户，加密文件无法在另一台电脑直接复用，请在新设备重新配置。

## 启动和本机检查

本版面向 Windows x64 和 Python 3.10，Linux、macOS 尚未验证。在已安装依赖的环境中运行 `python launch.py`，打开终端打印的地址。FastAPI 监听 `127.0.0.1`，从 7860 至 7880 选择空闲端口。Vue 3、JavaScript 模块和样式由同一服务提供，无需 npm。请通过服务地址打开页面，直接双击 HTML 无法连接工作台接口。

首次运行可以先做三项无需远端生图的检查。

1. 在当前地址后加 `/api/health` 检查服务响应，返回首页后确认模型和设置可见。
2. 进入「智能队列」，写一条示例提示词并保存。刷新后检查草稿和项数。只需测试时，选中后点「删除所选」，不要启动队列或提交 Batch。
3. 打开「GIF 工具」和「PNG 无损优化」。优化器需找到 Windows 版 OxiPNG，扫描前请核对目录并备份原图。

## 主页面和会话

参考图按选择顺序显示。上传中请等待，失败时重试或移除对应条目，再发送或保存。上传蒙版前先选择目标图。切换会话后，旧会话的上传结果不会加入新会话。已上传的本地文件仍可能留在 uploads 目录中。

左侧导航用于切换功能。主页面中央显示会话和输入区，右侧可查看及下载当前会话的 `chat.md`。首次使用时默认模型为 `gemini-nano-banana-3`，比例 `16:9`，尺寸 `8K`，任务 `GENERATE`，背景 `AUTO`，思考级别 `MINIMAL`。已启用「启动自动读取上次参数」时，以回填后的表单为准。

- **独立生成**默认关闭「携带历史消息」。若需连续编辑，请先确认当前会话，再勾选此项。发送前检查附件、历史开关和费用提示。
- **读取上次参数**可用于主页面、智能队列和后台表单。发送前保存的 `last_params.json` 可用于查看失败请求的设置。回填后请核对本地引用文件是否还在。
- **预设**由浏览器按站点保存。更换端口、浏览器或用户配置后，原预设可能不可见。若浏览器禁用存储或空间不足，请保留当前输入并检查存储权限。
- **任务状态**通过 SSE 更新。连接中断时，先检查服务和任务列表。刷新页面或恢复查询前请保留尚未保存的输入，避免再次提交同一任务。

## 普通队列与 Batch

1. 在「智能队列」创建任务组。单提示词模式保留整段换行，默认一次，可设置重复次数和差异化策略。多提示词任务包按非空行拆分，每行执行一次。若填写逐项参数，请核对每一项的尺寸、比例和思考级别。
2. 保存仅创建本地草稿。**手动选中**任务组，展开明细，检查项数、提示词、附件、普通队列和 Batch 的预估。主页面选择 Batch 也需到队列确认提交。
3. 选择一种执行方式。「启动普通队列」只执行选中组，Web 默认串行，页面没有并发调节项。「提交所选任务组为 Batch」把整组交给供应商并锁定，批处理结果会回写到该组。
4. 从任务组查看进度、画廊和可下载的 `chat.md`。中止普通队列可阻止后续派发，已发请求仍可能计费。Batch 的本地查询和远端执行各自独立，详见[恢复与费用说明](ASYNC-BILLING.md)。

## 本地图像工具

- **PNG 参数读取**支持拖入单张 PNG 并把参数应用到主页面或队列。PNG 必须含可识别的参数文本块。参考图文件可能已移动，只有文件名匹配或指纹不一致时，先检查预览再确认候选。未恢复参考图时，应用后请重新检查附件。
- **GIF 工具**将矩阵图按行列拆帧。设置帧间隔后先看预览，检查排列顺序及实际编码间隔，再保存结果。
- **PNG 无损优化**需要手动点击「开始扫描并优化」。生成时保存的待优化 PNG 带 `pending` 标记。优先用副本测试，选择无标记文件或重测前核对扫描范围。如需更改运行设置，先终止本轮再开始。找不到引擎时检查 `tools/` 中的 Windows 可执行文件或设置 `OXIPNG_BIN` 后重启。也可在已安装依赖的环境中通过 `python reencode_png.py` 启动独立工具。

## 备份、升级与回滚

**同一工作目录或状态目录同时只运行一个实例。** 不同安装目录或不同端口仍可能使用同一份状态。若已有服务，请打开其地址。需要隔离测试时，使用独立程序副本，并在启动前将 `BANANA_STUDIO_STATE_DIR` 指向另一个可写目录。

1. 记录未完成任务的供应商、类型和远端 ID。停止优化任务并退出旧服务，确认进程结束后再复制文件。
2. 备份完整状态目录。Windows 默认使用 `%LOCALAPPDATA%\BananaStudio`，指定 `BANANA_STUDIO_STATE_DIR` 时以该目录为准。`tasks.sqlite3` 保存远端任务和队列状态。另行备份项目下的 `uploads/`、`outputs/`、`exports/`、`config.json`、`last_params.json` 和本地凭据。保留程序旧版本及其依赖环境。浏览器预设需单独保留。
3. 备份完成后在原目录更新程序，保留项目数据和凭据，按[安装步骤](../README.zh-CN.md)更新依赖。启动后刷新页面，核对草稿、会话、历史图片和任务 ID。若有异常，保留原始备份和错误信息，暂缓发送。
4. 确认数据正确后再恢复未完成任务。需要回滚时，先退出新服务并另存新数据，再恢复旧程序及与它配套的状态和项目数据。核对升级期间已提交的远端任务，避免重复发送。`python launch.py --legacy-gradio` 仅切换到旧界面，不能恢复旧数据库。

## 常用本地接口

| 用途 | HTTP 接口 |
|---|---|
| 服务与初始选项 | `GET /api/health`、`GET /api/bootstrap` |
| 会话与记录 | `POST /api/sessions`、`GET /api/sessions/{session_id}`、`GET /api/sessions/{session_id}/chat.md` |
| 上传与读参 | `POST /api/uploads`、`POST /api/png/read`、`GET /api/last_params` |
| 估算与发送 | `POST /api/estimate`、`POST /api/generate` |
| 任务与事件 | `GET /api/tasks`、`GET /api/tasks/{job_id}`、`GET /api/events` |
| 后台与恢复 | `POST /api/tasks/background`、`POST /api/tasks/resume`、`POST /api/tasks/query`、`POST /api/tasks/{job_id}/stop`、`POST /api/tasks/{job_id}/resume-stopped` |
| 队列 | `GET /api/queue`、`POST /api/queue/groups`、`POST /api/queue/{group_id}/action`、`POST /api/queue/{group_id}/batch` |
| 图像工具 | `POST /api/plugins/gif/convert`、`GET /api/plugins/png-optimizer/status`、`POST /api/plugins/png-optimizer/start`、`POST /api/plugins/png-optimizer/stop` |
