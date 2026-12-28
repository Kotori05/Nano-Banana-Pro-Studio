"""Manually launch the PNG optimizer GUI, or run a guarded command-line batch."""
from __future__ import annotations

import argparse
from pathlib import Path
import signal
import threading

from plugins.png_plugin import guard
from plugins.png_plugin.runner import DEFAULT_DB, ROOT, Settings, run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, nargs='*', help='One or more directories, default outputs/')
    target = parser.add_mutually_exclusive_group()
    target.add_argument('--output', type=Path, help='Create copies in a separate directory (one source only)')
    target.add_argument('--in-place', action='store_true', help='Manually start guarded optimization of the selected directories')
    parser.add_argument('--unmarked', action='store_true', help='Include historical PNGs without a marker')
    parser.add_argument('--reoptimize', action='store_true', help='Retry optimized and no_gain files')
    parser.add_argument('--no-recursive', action='store_true')
    parser.add_argument('--jobs', type=int, choices=(1, 2, 3), default=1)
    parser.add_argument('--level', type=int, choices=range(7), default=2)
    parser.add_argument('--threshold', type=float, default=30, help='Total seconds for exploring further levels, 0 disables')
    parser.add_argument('--hard-limit', type=float, default=0, help='Optional maximum seconds per child, 0 disables')
    parser.add_argument('--watch', type=float, default=0, help='Rescan interval in seconds, 0 for one scan')
    parser.add_argument('--db', type=Path, default=DEFAULT_DB)
    parser.add_argument('--oxipng')
    parser.add_argument('--csv', type=Path)
    args = parser.parse_args(argv)
    if not args.in_place and not args.output:
        if args.source or args.csv:
            parser.error('Use --in-place or --output for a batch.')
        from plugins.png_plugin.gui import main as gui
        gui()
        return 0
    roots = tuple(p.absolute() for p in args.source) or (ROOT / 'outputs',)
    if args.output:
        if len(roots) != 1 or args.watch or args.output.exists():
            parser.error('--output expects a single input, a new destination and no --watch')
        source = roots[0]
        out = args.output.absolute()
        if out.resolve().is_relative_to(source.resolve()):
            parser.error('Choose an output folder outside the input.')
        from plugins.png_plugin.catalog import _walk
        files = [source] if source.is_file() else _walk(roots, not args.no_recursive, lambda: False)
        out.mkdir(parents=True, exist_ok=False)
        for path in files:
            if path.suffix.lower() != '.png':
                continue
            dest = out / (path.name if source == path else path.relative_to(source))
            dest.parent.mkdir(parents=True, exist_ok=True)
            guard.snapshot(path, dest, guard.version(path))
        roots = (out,)
    options = Settings(roots, not args.no_recursive, args.unmarked, args.reoptimize, args.jobs,
                       args.level, args.threshold, args.hard_limit or None, args.watch, args.db, args.oxipng)
    stop = threading.Event()
    old = signal.signal(signal.SIGINT, lambda *_: stop.set())
    try:
        if args.csv and args.csv.exists():
            parser.error('CSV already exists')
        stats = run(options, stop, csv_path=args.csv)
        print(stats)
        return 130 if stop.is_set() else int(bool(stats['failed'] or stats['skipped']))
    finally:
        signal.signal(signal.SIGINT, old)


if __name__ == '__main__':
    raise SystemExit(main())
