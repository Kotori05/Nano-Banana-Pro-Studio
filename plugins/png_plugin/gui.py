"""Desktop controls for the offline optimizer. Tk is imported only on GUI launch."""
from __future__ import annotations

import queue
import threading
from pathlib import Path

from .runner import ROOT, Settings, run


def main():
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    from tkinter.scrolledtext import ScrolledText

    root = tk.Tk()
    root.title('Banana Studio · PNG 无损优化')
    root.geometry('910x710')
    root.minsize(800, 630)
    page = ttk.Frame(root, padding=16)
    page.pack(fill='both', expand=True)
    page.columnconfigure(0, weight=1)
    page.rowconfigure(7, weight=1)
    ttk.Label(page, text='PNG 无损优化', font=('TkDefaultFont', 17, 'bold')).grid(row=0, sticky='w')
    ttk.Label(page, text='仅在校验通过且包含新标记的文件更小时替换。APNG、符号链接和目录联接始终跳过。').grid(row=1, sticky='w', pady=(3, 10))
    paths = ttk.LabelFrame(page, text='扫描目录', padding=8)
    paths.grid(row=2, sticky='ew')
    paths.columnconfigure(0, weight=1)
    folders = tk.Listbox(paths, height=4, selectmode='extended', exportselection=False)
    folders.grid(row=0, column=0, rowspan=2, sticky='nsew', padx=(0, 10))
    folders.insert('end', str(ROOT / 'outputs'))

    def add():
        folder = filedialog.askdirectory(parent=root, mustexist=True)
        if folder and str(Path(folder)) not in folders.get(0, 'end'):
            folders.insert('end', str(Path(folder)))

    def remove():
        for index in reversed(folders.curselection()):
            folders.delete(index)

    ttk.Button(paths, text='添加目录…', command=add).grid(row=0, column=1)
    ttk.Button(paths, text='移除所选', command=remove).grid(row=1, column=1)
    settings = ttk.Frame(page)
    settings.grid(row=3, sticky='ew', pady=10)
    flags = []
    for i, label in enumerate(('递归子目录', '包含无标记历史图', '重测已优化和无收益图片', '每 30 秒重新扫描')):
        var = tk.BooleanVar(value=i == 0)
        flags.append(var)
        ttk.Checkbutton(settings, text=label, variable=var).grid(row=0, column=i, sticky='w', padx=(0, 14))
    values = []
    for i, (label, default, maximum) in enumerate((('并行图片', 1, 3), ('起始等级', 2, 6),
                                                  ('额外探测门限（秒）', 30, 86400), ('极端时限（秒，0 关闭）', 0, 604800))):
        ttk.Label(settings, text=label).grid(row=1, column=i, sticky='w', pady=(10, 2))
        entry = ttk.Spinbox(settings, from_=1 if not i else 0, to=maximum, width=12)
        entry.set(default)
        entry.grid(row=2, column=i, sticky='w')
        values.append(entry)
    toolbar = ttk.Frame(page)
    toolbar.grid(row=4, sticky='ew', pady=4)
    state = tk.StringVar(value='等待手动启动')
    totals = tk.StringVar(value='默认只处理 pending 图片，设置在本次启动时锁定。')
    messages = queue.SimpleQueue()
    cancel = threading.Event()
    running = closing = False

    def worker(options):
        try:
            run(options, cancel, lambda text: messages.put(('log', text)),
                lambda stats, recent: messages.put(('stats', (stats, recent))))
        except Exception as exc:
            messages.put(('log', f'异常 · {exc}'))
        finally:
            messages.put(('done', None))

    def start():
        nonlocal running
        if running:
            return
        try:
            jobs, level, threshold, hard = (int(x.get()) for x in values)
            recursive, unmarked, reoptimize, watch = (x.get() for x in flags)
            options = Settings(tuple(Path(x) for x in folders.get(0, 'end')), recursive, unmarked,
                               reoptimize, jobs, level, threshold, hard or None, 30 if watch else 0)
        except ValueError as exc:
            messagebox.showerror('检查目录和参数', str(exc), parent=root)
            return
        cancel.clear()
        running = True
        go.state(['disabled'])
        stop.state(['!disabled'])
        state.set('扫描和优化中')
        threading.Thread(target=worker, args=(options,), name='png-scheduler').start()

    def abort():
        cancel.set()
        stop.state(['disabled'])
        state.set('正在终止压缩并清理临时文件…')

    go = ttk.Button(toolbar, text='开始扫描并优化', command=start)
    go.pack(side='left')
    stop = ttk.Button(toolbar, text='终止本轮', command=abort, state='disabled')
    stop.pack(side='left', padx=8)
    ttk.Label(toolbar, textvariable=state).pack(side='left', padx=12)
    ttk.Label(page, textvariable=totals).grid(row=5, sticky='w', pady=6)
    table = ttk.Treeview(page, columns=('name','state','level','saved','retries','reason'), show='headings', height=6)
    for key, title, width in zip(table['columns'], ('文件','状态','等级','节省 MiB','重试','说明'), (240,85,45,76,45,270)):
        table.heading(key, text=title)
        table.column(key, width=width, minwidth=32)
    table.grid(row=6, sticky='ew', pady=5)
    log = ScrolledText(page, height=7, wrap='word', state='disabled')
    log.grid(row=7, sticky='nsew')

    def pump():
        nonlocal running
        for _ in range(150):
            try:
                kind, value = messages.get_nowait()
            except queue.Empty:
                break
            if kind == 'log':
                log.configure(state='normal')
                log.insert('end', value + '\n')
                if int(log.index('end-1c').split('.')[0]) > 1500:
                    log.delete('1.0','501.0')
                log.see('end')
                log.configure(state='disabled')
            elif kind == 'stats':
                data, recent = value
                totals.set('等待 {queued}   运行 {running}   已优化 {optimized}   无收益 {no_gain}   跳过 {skipped}   失败 {failed}   取消 {cancelled}'.format(**data) + f"   累计节省 {data['saved']/1048576:.2f} MiB")
                table.delete(*table.get_children())
                for r in recent:
                    table.insert('', 'end', values=(Path(r['path']).name, r['state'], r['level'] if r['level'] is not None else '—', f"{r['saved']/1048576:.3f}", r['retries'], r['reason']))
            elif kind == 'done':
                running = False
                go.state(['!disabled'])
                stop.state(['disabled'])
                state.set('已终止' if cancel.is_set() else '本轮结束')
        if closing and not running:
            root.destroy()
        else:
            root.after(150, pump)

    def close():
        nonlocal closing
        closing = True
        if running:
            abort()

    root.protocol('WM_DELETE_WINDOW', close)
    root.after(100, pump)
    root.mainloop()
