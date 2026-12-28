"""Banana Studio launcher: FastAPI + no-build Vue workbench by default.

The previous Gradio UI stays available for rollback with --legacy-gradio.
"""
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

from nbp.config import find_free_port, load_google_api_key_from_file, load_openai_api_key_from_file
from nbp.studio_lock import StudioBusy, StudioLock


def main() -> None:
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    root = Path(__file__).resolve().parent
    os.chdir(root)
    for name in ("outputs", "exports", "plugins", "uploads"):
        (root / name).mkdir(exist_ok=True)
    load_google_api_key_from_file()
    load_openai_api_key_from_file()
    port = find_free_port(7860, 7880, host="127.0.0.1")
    try:
        if "--legacy-gradio" in sys.argv:
            with StudioLock(root, port):
                legacy_main(root, port)
            return
        import uvicorn
        from nbp.web_app import WebStudio, create_web_app

        studio = WebStudio(port=port)
        try:
            print(f"[banana] app root: {root}", flush=True)
            print(f"[banana] FastAPI + Vue ESM (no build) on http://127.0.0.1:{port}", flush=True)
            uvicorn.run(create_web_app(studio), host="127.0.0.1", port=port, log_level="info", access_log=False)
        finally:
            studio.close()
    except StudioBusy as exc:
        raise SystemExit(str(exc)) from None


def legacy_main(root: Path, port: int) -> None:
    from starlette.middleware import Middleware
    from starlette.middleware.base import BaseHTTPMiddleware
    from nbp.ui import create_gradio_app

    class SvgDownloadMiddleware(BaseHTTPMiddleware):
        async def dispatch(self, request, call_next):
            response = await call_next(request)
            if "/file=" in request.url.path and response.headers.get("content-type", "").startswith("image/svg+xml"):
                disposition = response.headers.get("content-disposition", "inline")
                response.headers["content-disposition"] = disposition.replace("inline", "attachment", 1)
                response.headers["content-security-policy"] = "sandbox; default-src 'none'"
            return response

    allowed_paths = [str((root / name).resolve()) for name in (".", "outputs", "exports")]
    demo = create_gradio_app()
    demo.queue(default_concurrency_limit=16)
    demo.launch(server_name="127.0.0.1", server_port=port, allowed_paths=allowed_paths,
                app_kwargs={"middleware": [Middleware(SvgDownloadMiddleware)]},
                blocked_paths=[str((root / name).resolve()) for name in (
                    "OPENAI_API_KEY.txt", "GOOGLE_CLOUD_API_KEY.txt", "GOOGLE_CLOUD_API_KEY.json", "service_account.json",
                )])
    print(f"[banana] legacy Gradio running on http://127.0.0.1:{port}", flush=True)


if __name__ == "__main__":
    main()
