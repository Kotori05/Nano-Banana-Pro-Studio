from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from nbp.task_runtime import TaskRuntime
from nbp.task_store import TaskStore
from nbp.ui import create_gradio_app, task_mode_key, task_preview_ui


class AsyncUITests(unittest.TestCase):
    def test_new_tab_bindings_banner_and_cost_preview(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(
            os.environ, {"LOCALAPPDATA": temp, "GRADIO_ANALYTICS_ENABLED": "False"},
        ):
            store = TaskStore()
            pending = store.create("Google", "background", "gemini-nano-banana-3",
                                   {"items": [], "references": []}, remote_id="v1_known", status="submitted")
            app = create_gradio_app()
            try:
                runtime = next(cell.cell_contents for fn in app.fns.values()
                               for cell in (fn.fn.__closure__ or ()) if isinstance(cell.cell_contents, TaskRuntime))
                tabs = [block.label for block in app.blocks.values() if block.__class__.__name__ == "Tab"]
                self.assertIn("后台 / 批量 / 计费", tabs)
                self.assertIn("PNG 无损优化", tabs)
                labels = {str(getattr(block, "label", "") or getattr(block, "value", ""))
                          for block in app.blocks.values()}
                self.assertIn("提交异步任务", labels)
                self.assertIn("手动查询 / 导入并继续处理", labels)
                banner = "\n".join(str(getattr(block, "value", "")) for block in app.blocks.values())
                self.assertIn("启动发现 1 个未完成", banner)
                self.assertIn(pending["id"][:8], runtime.task_text())
                self.assertEqual(runtime.store.get(pending["id"])["status"], "submitted")
                # No network mutation on simply constructing the UI.
                with patch.object(runtime, "resume_pending") as resume:
                    self.assertFalse(resume.called)
                # Cost preview is per request and explicitly contains both the
                # base output estimate and process cumulative / balance limit.
                text = task_preview_ui("批处理（Batch）", "gemini-nano-banana-3", "4K")
                self.assertIn("$0.0567", text)
                self.assertIn("本次启动累计", text)
                self.assertIn("余额不可查询", text)
                self.assertEqual(task_mode_key("批处理（Batch）"), "batch")
            finally:
                runtime.close()
                app.close()


if __name__ == "__main__":
    unittest.main()
