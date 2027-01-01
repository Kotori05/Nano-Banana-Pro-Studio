# 后台任务、批处理、恢复与计费

**3.0.0** · [中文指南](../README.zh-CN.md) · [Web 工作台](WEB-REBUILD.md) · [发行说明](RELEASE.md)

下文的 Background、Batch 与价格估算适用于官方服务。第三方费用记为待核算，按第三方账单结算。切换自定义地址后，旧后台任务的查询和补取仍使用官方接口和官方凭据。普通队列草稿绑定保存时的服务版本，变更配置后请核对并重新保存。

**提交超时后先查任务，避免重复付费。** 远端 ID 是找回 Background 或 Batch 结果的关键。即时请求断线后可能已经计费，通常无法通过工作台按 ID 恢复。以下说明针对本版客户端，供应商的模型权限、保存期限、配额和最终费用以实际账号为准。

## 选择发送方式

| 方式 | 如何发起 | 恢复范围 |
|---|---|---|
| 即时生成 | 主页面「自动」中走即时接口的请求，或启动普通队列 | 本机保存参数，重新发送可能再次计费 |
| Google Background | 自动分流或显式选择 Background，使用 NB3 的 Interactions 接口 | 按 Interaction ID 查询，使用 `background=true` 和 `store=true` |
| OpenAI Background | 显式选择 Background，经 Responses 图片工具生成 | 按 Response ID 查询，可能另有主线模型费用 |
| Google / OpenAI Batch | 保存并选中队列组，再点「提交所选任务组为 Batch」 | 按批次 ID 查询，结果回写原组，可出现部分成功 |

### Google

主页面「自动」仅在以下条件同时满足时将 NB3 请求交给 Background。

- 有 Gemini Developer API Key，且未携带会话历史。
- 关闭网页和图片搜索，使用预设尺寸，附件中没有视频。
- 任务为 `GENERATE`，或通过提示词执行的 `LAYERS`、`SEGMENT`、`DENSE_SEGMENT`、`DEPTH`、`NORMALS`。

其余有效请求走即时路径，包括 `MASK_EDIT`、`UPSCALE`、`SVG_LAYERING` 和带搜索的常规生成。显式选择 Background 时，不兼容的组合会被拒绝。搜索只能用于 `GENERATE`。自定义尺寸需要 Vertex AI 即时生成。仅有 Vertex 服务账号时无法创建 Google Background 或 Batch。

Google Batch 使用 `batchGenerateContent`，只开放 `GENERATE`，可内联参考图。本地请求体上限为 16 MiB，过大时请减少附件或拆分任务组。NB3 Batch 不支持网页或图片搜索，需要搜索时可用普通队列。

### OpenAI

「自动」使用 Images 生成或编辑接口。Images 的 `background` 参数控制图片背景，服务端后台执行使用 Responses 的 `image_generation` 工具。主线模型可通过 `BANANA_OPENAI_HOST_MODEL` 配置，需具备使用图片工具的权限。

Background 和 Batch 支持选择质量，每项固定输出一张 PNG。需要指定压缩率、其他格式、透明背景、多张或蒙版时，使用主页面即时路径。Batch 只接受无参考图的文生图，客户端对上传的 JSONL 设置 190 MiB 上限。输出和错误记录按 `custom_id` 与原项关联，返回顺序可能改变。

## 从提交到恢复

1. **提交前**，工作台保存最近发送的参数。普通队列按组保存基础提示词与参数。`last_params.json` 可能包含提示词和本地素材路径。「读取上次参数」只填入表单，不能证明供应商已收到请求。
2. **提交时**，Background 和 Batch 在本地 SQLite 中登记任务，收到远端 ID 后写入记录。若只看到 `creating` 或 `unknown` 且没有远端 ID，请检查控制台的 `[RECV]` 和 `[TASK_ID]` 以及供应商记录。工作台不会自动重发状态未知的创建请求。没有远端 ID 时，可能无法恢复。
3. **等待时**，成功提交后先查询一次，随后 Background 默认每 15 秒、Batch 默认每 60 秒查询同一 ID。可在启动前分别设置 `BANANA_POLL_BACKGROUND_SECONDS` 和 `BANANA_POLL_BATCH_SECONDS`，最短 5 秒。浏览器通过 SSE 接收本地快照。网络暂时中断时可继续查询原任务。
4. **暂停时**，「停止本地查询」仅暂停本机轮询。远端仍可能运行和计费。需要继续时点「明确恢复查询」。若要取消远端执行，请查看供应商是否提供取消功能。
5. **重启后**，检查凭据并点击「确认并恢复未完成任务」。对于缺少密钥的任务，补齐原账号凭据后再确认。请保留原状态目录、会话文件和图片，参见[备份与回滚](WEB-REBUILD.md)。

## 手动查询与部分成功

在「服务端后台 / 批量 / 计费」中选择供应商、任务类型并填写**远端 ID**，点击「只查询 / 下载，不重发」。如本地没有原记录，可按 ID 导入仍可访问的任务，原提示词及参数可能缺失。不要把本地短 ID 当作远端 ID。

- **远端完成但本地缺图**时，先手动查询并检查文件状态。勾选「补取本地缺失或损坏的文件」后再次查询，可按原 ID 修复缺件。暂时不可读的文件请先排查占用和权限。供应商已清理的结果可能无法重新下载。
- **`partial`** 表示部分成功。先核对各项结果和错误，再决定是否只为失败项创建新任务。整组重发可能重复计费。
- **普通队列**仅在明确的连接建立超时 `ConnectTimeout` 时允许自动重试。HTTP 429、服务端错误、读取超时和响应中断不触发自动重发。中止队列不会撤回已发送请求。

## 如何读费用

工作台以美元显示本地估算。提交前先看每项和全组的计价提示，尤其注意重复次数。**「待核算」表示金额未知，仍可能扣费。**

- Google 预估按模型、尺寸和执行模式计算基础图像输出费。输入图文、文字与思考输出、搜索、自定义尺寸和税费可能另计。NB3 Background 使用标准输出估算，Batch 使用对应的批量费率。
- OpenAI 的单张费用取决于实际 token 用量。工作台仅在响应提供足够的 `usage` 时估算，输入明细不足时可能低估。Responses 还涉及主线模型，无法拆分的部分保留为待核算。
- 累计金额只覆盖当前进程登记的请求，重启后重新累计。历史任务可保留各自的费用字段。普通项目 API Key 无法在本工作台查询账号余额，最终金额请以供应商账单为准。

可查阅 [Gemini API 价格](https://ai.google.dev/gemini-api/docs/pricing)、[Vertex AI 价格](https://cloud.google.com/vertex-ai/generative-ai/pricing)、[OpenAI API 价格](https://openai.com/api/pricing/)、[OpenAI Background](https://developers.openai.com/api/docs/guides/background) 和 [OpenAI Batch](https://developers.openai.com/api/docs/guides/batch) 了解供应商的最新规定。
