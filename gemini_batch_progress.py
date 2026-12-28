"""Google Gemini Batch 只读查询及原图回收。Python 3.10+，无需 SDK。"""
import argparse
import base64
import getpass
import json
import os
import re
import time
import threading
import sys
import urllib.request as http
from urllib.error import HTTPError
from pathlib import Path
from datetime import datetime

HOST = 'https://generativelanguage.googleapis.com'

class NoRedirect(http.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None

def fetch(endpoint, target, key):
    req = http.Request(HOST + endpoint, headers={'x-goog-api-key': key}, method='GET')
    temp = target.with_suffix('.part')
    start = last = time.monotonic()
    received = 0
    total = None
    stop = threading.Event()
    def report():
        now = time.monotonic()
        phase = '连接或等待 Google 响应头' if total is None else '接收数据'
        pct = f' / {total/1048576:.2f} MiB ({received/total:.1%})' if total else ''
        print(f'[{target.name}] {phase} | {now-start:.0f} 秒 | {received/1048576:.2f} MiB{pct} | 距上次数据 {now-last:.0f} 秒', flush=True)
    def watch():
        while not stop.wait(5):
            report()
    report()
    thread = threading.Thread(target=watch, daemon=True)
    thread.start()
    try:
        with http.build_opener(NoRedirect).open(req, timeout=600) as src, temp.open('xb') as dst:
            total = int(src.headers.get('Content-Length') or 0)
            print('HTTP', src.status, '开始接收', flush=True)
            while True:
                chunk = src.read1(256 * 1024)
                if not chunk:
                    break
                dst.write(chunk)
                received += len(chunk)
                last = time.monotonic()
            if total and received != total:
                raise IOError('下载不完整，请重新查询')
        temp.rename(target)
        report()
        print('接收完成，正在解析', target.name, flush=True)
    finally:
        stop.set()
        thread.join()

def records(result, folder, key):
    name = result.get('responsesFile') or result.get('fileName')
    if name:
        if not re.fullmatch(r'files/[\w.-]+', name) or name.endswith(('/.', '/..')):
            raise ValueError('结果文件 ID 格式异常')
        path = folder / 'results.jsonl'
        print('下载结果文件', name)
        fetch('/download/v1beta/' + name + ':download?alt=media', path, key)
        with path.open(encoding='utf-8-sig') as f:
            for i, line in enumerate(f, 1):
                if line.strip():
                    try:
                        yield json.loads(line)
                    except ValueError:
                        print('无法解析结果行', i)
    else:
        items = result.get('inlinedResponses', [])
        if isinstance(items, dict):
            items = items.get('inlinedResponses') or items.get('responses') or []
        yield from items

def save(row, index, folder):
    count = 0
    for c, candidate in enumerate(row.get('candidates') or [], 1):
        for p, part in enumerate((candidate.get('content') or {}).get('parts') or [], 1):
            data = part.get('inlineData') or part.get('inline_data') or {}
            mime = data.get('mimeType') or data.get('mime_type') or ''
            if not data.get('data') or (mime and not mime.startswith('image/')):
                continue
            try:
                raw = base64.b64decode(data['data'], validate=True)
            except ValueError:
                print('图片编码异常', index, c, p)
                continue
            ext = 'bin'
            for sig, fmt in [(b'\x89PNG','png'), (b'\xff\xd8','jpg'), (b'GIF8','gif'), (b'RIFF','webp')]:
                if raw.startswith(sig):
                    ext = fmt
                    break
            tag = '_thought' if part.get('thought') else ''
            filename = f'request_{index:03}_c{c}_p{p}{tag}.{ext}'
            path = folder.parent / filename
            if path.exists() and path.read_bytes() != raw:
                path = folder / filename
            if not path.exists():
                temp = folder / (filename + '.part')
                temp.write_bytes(raw)
                temp.rename(path)
            info = ''
            try:
                from PIL import Image
                with Image.open(path) as im:
                    info = f'{im.width} x {im.height}'
            except ImportError:
                pass
            except Exception as exc:
                info = str(exc)
            print(path, f'{len(raw)/1048576:.2f} MiB', info)
            count += 1
    return count

def run(batch, root, key):
    folder = root / batch / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True)
    print('本次查询目录', folder)
    path = folder / 'status.json'
    fetch('/v1beta/batches/' + batch, path, key)
    with path.open(encoding='utf-8') as f:
        job = json.load(f)
    meta = job.get('metadata') or job
    state = meta.get('state') or job.get('state')
    stats = meta.get('batchStats') or job.get('batchStats') or {}
    print('状态', state, '模型', meta.get('model', '未知'))
    print('Google 请求数 requestCount =', stats.get('requestCount', '未返回'))
    print('批次统计', stats)
    if job.get('error'):
        print('任务错误', job['error'])
    result = job.get('response') or job.get('dest') or {}
    if not result:
        print('暂无可提取的结果。若仍在排队或运行，请稍后再次查询。')
        return
    rows = images = 0
    for rows, item in enumerate(records(result, folder, key), 1):
        row = item.get('response') or item
        if row.get('error') or item.get('error'):
            print('请求异常', rows, row.get('error') or item.get('error'))
            continue
        images += save(row, rows, folder)
    print('结果记录数', rows, '图片数（含已保存及思考图片）', images)
    if not images:
        print('未提取到图片，请检查原始结果。字段', list(result))
    elif os.name == 'nt':
        os.startfile(str(folder.parent))

def main():
    print('Gemini Batch 只读查询 · 进度版', flush=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', nargs='?', help='完整 batches/ID 或纯 ID')
    parser.add_argument('-o','--output',type=Path,default=Path.home()/'Downloads'/'GeminiBatch')
    args = parser.parse_args()
    batch = (args.batch or input('请输入 Google Batch ID：')).strip().removeprefix('batches/')
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', batch):
        raise ValueError('请使用 Google 远端批次 ID')
    key = (os.getenv('GEMINI_API_KEY') or os.getenv('GOOGLE_API_KEY') or getpass.getpass('Google API Key（隐藏输入）：')).strip()
    if not key:
        raise ValueError('未输入 API Key')
    run(batch, args.output.expanduser().resolve(), key)

if __name__ == '__main__':
    code = 0
    try:
        main()
    except KeyboardInterrupt:
        print('已停止本地查询，未取消云端任务')
        code = 130
    except HTTPError as exc:
        print('HTTP', exc.code, '请检查 API Key、所属项目、远端 ID 和结果有效期。')
        code = 1
    except (OSError, ValueError, EOFError) as exc:
        print('查询或保存失败', repr(exc))
        code = 1
    finally:
        if len(sys.argv) == 1 and sys.stdin.isatty():
            input('按回车退出...')
    sys.exit(code)
