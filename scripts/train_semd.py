#!/usr/bin/env python
from __future__ import annotations

import argparse
from gw_lens_classifier.utils.config import load_config, apply_overrides
from gw_lens_classifier.semd.main import run_semd


def main():
    parser = argparse.ArgumentParser(description="Train SEMD image baseline")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("overrides", nargs="*", help="Optional KEY=VALUE overrides")
    args = parser.parse_args()
    cfg = apply_overrides(load_config(args.config), args.overrides)
    run_semd(cfg)


if __name__ == "__main__":
    main()
