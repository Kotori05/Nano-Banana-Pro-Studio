"""Studio plugin entry. Only an explicit button click starts the offline worker."""
import atexit
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading

ROOT = Path(__file__).resolve().parents[1]


def worker_main(folder):
    sys.path.insert(0, str(ROOT))
    from plugins.png_plugin.runner import Settings, run
    from plugins.png_plugin.watchdog import psutil

    config = json.loads((folder / 'settings.json').read_text(encoding='utf-8'))
    parent = config.pop('parent')
    config['roots'] = tuple(Path(p) for p in config['roots'])
    stop = threading.Event()

    def monitor():
        while not stop.wait(0.3):
            if (folder / 'stop').exists() or not psutil.pid_exists(parent):
                stop.set()

    def update(stats, recent):
        for name, payload in (('stats.json', stats), ('recent.json', recent)):
            temp = folder / (name + '.part')
            temp.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')
            try:
                os.replace(temp, folder / name)
            except PermissionError:
                pass  # Windows reader may briefly hold the previous snapshot.

    threading.Thread(target=monitor, daemon=True).start()
    try:
        stats = run(Settings(**config), stop, update=update)
        print('已终止' if stop.is_set() else '本轮结束', flush=True)
        return int(bool(stats['failed']))
    finally:
        stop.set()


if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] != '--worker':
        raise SystemExit('Open this plugin from Studio or use reencode_png.py')
    raise SystemExit(worker_main(Path(sys.argv[2])))


import gradio as gr


class Controller:
    def __init__(self):
        self.lock = threading.RLock()
        self.process = self.temp = None

    def active(self):
        return self.process is not None and self.process.poll() is None

    def start(self, folders, recursive, unmarked, reoptimize, watch, jobs, level, threshold, hard_limit):
        with self.lock:
            if self.active():
                raise gr.Error('已有优化任务在运行。请先终止本轮，再应用新设置。')
            roots = list(dict.fromkeys(str((ROOT / Path(line.strip().strip('"')).expanduser()).absolute())
                                       for line in folders.splitlines() if line.strip()))
            if not roots or not all(Path(p).is_dir() for p in roots):
                raise gr.Error('请填写存在的目录，每行一个。相对路径从 Studio 根目录开始。')
            config = dict(roots=roots, recursive=recursive, unmarked=unmarked, reoptimize=reoptimize,
                          interval=30 if watch else 0, jobs=int(jobs), level=int(level),
                          threshold=float(threshold), hard_limit=float(hard_limit) or None, parent=os.getpid())
            if self.temp:
                self.temp.cleanup()
            self.temp = tempfile.TemporaryDirectory(prefix='studio-png-', ignore_cleanup_errors=True)
            folder = Path(self.temp.name)
            (folder / 'settings.json').write_text(json.dumps(config), encoding='utf-8')
            with (folder / 'worker.log').open('wb') as log:
                self.process = subprocess.Popen(
                    [sys.executable, '-B', '-X', 'utf8', '-u', str(Path(__file__).resolve()), '--worker', str(folder)],
                    cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
                )
            return self.status()

    def stop(self):
        with self.lock:
            if self.active():
                (Path(self.temp.name) / 'stop').touch()
            return self.status()

    def status(self):
        with self.lock:
            if self.process is None:
                return '等待手动启动', ''
            folder = Path(self.temp.name)
            rc = self.process.poll()
            state = ('正在终止' if (folder / 'stop').exists() else '运行中') if rc is None else (
                '已终止' if (folder / 'stop').exists() else '已完成' if rc == 0 else '执行异常，请查看日志')
            try:
                stats = json.loads((folder / 'stats.json').read_text(encoding='utf-8'))
                state += ' · 等待 {queued} · 运行 {running} · 优化 {optimized} · 无收益 {no_gain} · 跳过 {skipped} · 失败 {failed}'.format(**stats)
                state += f" · 累计节省 {stats['saved']/1048576:.2f} MiB"
            except (OSError, ValueError):
                pass
            with (folder / 'worker.log').open('rb') as log:
                log.seek(max(0, os.fstat(log.fileno()).st_size - 16384))
                return state, log.read().decode('utf-8', 'replace')

    def close(self):
        with self.lock:
            if self.active():
                (Path(self.temp.name) / 'stop').touch()
                try:
                    self.process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    return
            if self.temp:
                self.temp.cleanup()
                self.temp = self.process = None


def create_tab():
    controller = Controller()
    atexit.register(controller.close)
    with gr.Tab('PNG 无损优化'):
        gr.Markdown('### PNG 无损优化\n点击开始后才启动独立进程。只替换校验通过且更小的文件。修改设置后请重新开始。')
        with gr.Row():
            with gr.Column(scale=4):
                folders = gr.Textbox(label='扫描目录（每行一个）', value=str(ROOT / 'outputs'), lines=3)
                recursive = gr.Checkbox(label='递归扫描子目录', value=True)
                unmarked = gr.Checkbox(label='包含无标记历史图片', value=False)
                reoptimize = gr.Checkbox(label='重测已优化或无收益的图片', value=False)
                watch = gr.Checkbox(label='每 30 秒重新扫描', value=False)
                with gr.Row():
                    jobs = gr.Slider(1, 3, value=1, step=1, label='并行图片数')
                    level = gr.Slider(0, 6, value=2, step=1, label='起始压缩等级')
                with gr.Row():
                    threshold = gr.Number(label='额外探测门限（秒）', value=30, minimum=0, precision=0)
                    hard_limit = gr.Number(label='极端时限（秒，0 关闭）', value=0, minimum=0, precision=0)
                with gr.Row():
                    start = gr.Button('开始扫描并优化', variant='primary')
                    stop = gr.Button('终止本轮', variant='stop')
            with gr.Column(scale=5):
                status = gr.Textbox(label='优化状态', value='等待手动启动', interactive=False)
                log = gr.Textbox(label='优化日志', lines=18, interactive=False, autoscroll=True)
                gr.Markdown('默认只处理 `pending`。旧版 Studio 生成的 PNG 通常没有标记，首次处理请勾选「包含无标记历史图片」。')
        outputs = [status, log]
        start.click(controller.start, inputs=[folders, recursive, unmarked, reoptimize, watch, jobs, level, threshold, hard_limit], outputs=outputs, queue=False, api_name=False)
        stop.click(controller.stop, outputs=outputs, queue=False, api_name=False)
        gr.Timer(2).tick(controller.status, outputs=outputs, queue=False, show_progress='hidden', api_name=False)
