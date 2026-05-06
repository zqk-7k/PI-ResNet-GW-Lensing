#!/usr/bin/env python
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path


def patch_script(text: str, output_dir: str, tmp_dir: str | None) -> str:
    text = re.sub(r'SAVE_DIR\s*=\s*["\'][^"\']+["\']', f'SAVE_DIR = r"{output_dir}"', text, count=1)
    if tmp_dir is not None:
        if re.search(r'tmp_dir\s*=\s*["\'][^"\']+["\']', text):
            text = re.sub(r'tmp_dir\s*=\s*["\'][^"\']+["\']', f'tmp_dir = r"{tmp_dir}"', text, count=1)
        else:
            text = re.sub(r'tmp_dir\s*=\s*tempfile\.gettempdir\(\)', f'tmp_dir = r"{tmp_dir}"', text, count=1)
    return text


def main():
    parser = argparse.ArgumentParser(description="Run an original legacy data-generation script with patched output paths")
    parser.add_argument("--script", required=True, help="Legacy script path")
    parser.add_argument("--output-dir", required=True, help="Output directory replacing SAVE_DIR")
    parser.add_argument("--tmp-dir", default=None, help="Optional temporary directory")
    args = parser.parse_args()

    script = Path(args.script)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.tmp_dir:
        Path(args.tmp_dir).mkdir(parents=True, exist_ok=True)

    patched = patch_script(script.read_text(encoding="utf-8"), str(output_dir), args.tmp_dir)
    patched_path = output_dir / f"patched_{script.name}"
    patched_path.write_text(patched, encoding="utf-8")
    print(f"[legacy] executing {patched_path}")
    subprocess.run([sys.executable, str(patched_path)], check=True)


if __name__ == "__main__":
    main()
