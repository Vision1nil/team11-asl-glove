#!/usr/bin/env python3
"""Dry-run or apply the one-time legacy dataset registry migration."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from asl_glove.dataset_migration import (
    DatasetMigrationError,
    migrate_legacy_runtime,
)
from asl_glove.runtime_lock import RuntimeLockError


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--apply", action="store_true")
    return parser


def main() -> int:
    args = _parser().parse_args()
    try:
        report = migrate_legacy_runtime(
            data_root=args.data_root,
            dataset_root=args.dataset_root,
            model_root=args.model_root,
            apply=args.apply,
        )
    except (DatasetMigrationError, RuntimeLockError) as exc:
        code = getattr(exc, "code", "migration_failed")
        print(json.dumps({"code": code, "error": str(exc)}, sort_keys=True), file=sys.stderr)
        return 1
    print(json.dumps(report.as_dict(), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
