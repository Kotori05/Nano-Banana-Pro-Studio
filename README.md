# Nano Banana Pro Studio

**2026.12.29-rc10** · Windows x64 候选版 · [中文指南](README.zh-CN.md) · [English guide](README.en-US.md) · [发行说明](docs/RELEASE.md)

Banana Studio 在本机运行 FastAPI + Vue 3 工作台。可用 Gemini 或 OpenAI GPT Image 生成、编辑图片，保存队列草稿，跟踪远端任务，并在本机读取 PNG 参数、制作 GIF 和优化 PNG。**生图会把提示词及选中的素材发送给供应商，可能产生费用。**

## 在 Windows 上启动

解压发行包，在包含 `launch.py` 的目录打开 PowerShell。下列命令使用 Python 3.10 和 Windows Python 启动器 `py`。

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -c requirements-win-py310.lock.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe launch.py
```

打开终端打印的 `http://127.0.0.1:端口`。前端随包提供，无需安装 Node.js 或构建网页。可先保存一个队列草稿检查工作台，保存后不会自动发送。若需旧版 Gradio，请先停止当前服务，再运行 `.\.venv\Scripts\python.exe launch.py --legacy-gradio`。

本版面向 Windows，随包提供 Windows 版 OxiPNG。Linux 和 macOS 尚未验证。同一状态目录一次只运行一个实例，升级前先退出旧服务并备份数据。

推荐使用上面的锁定版本。仅在自行测试其他依赖组合时省略 `-c requirements-win-py310.lock.txt`。

## 下一步

- [中文指南](README.zh-CN.md)和 [English guide](README.en-US.md) 介绍凭据、首次生成、参考图编辑和任务恢复。
- [Web 工作台手册](docs/WEB-REBUILD.md)说明如何选组、使用图像工具、备份及回滚。
- [后台任务与计费](docs/ASYNC-BILLING.md)说明哪些请求可按 ID 恢复，以及如何处理提交超时和本地结果缺失。
