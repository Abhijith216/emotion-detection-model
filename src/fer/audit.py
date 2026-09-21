"""Validate a FER-2013 directory before training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from .constants import CLASS_NAMES


def audit_dataset(data_dir: str | Path) -> dict:
    root = Path(data_dir)
    report: dict[str, object] = {"data_dir": str(root), "splits": {}}
    errors: list[str] = []
    for split in ("train", "test"):
        split_dir = root / split
        if not split_dir.is_dir():
            errors.append(f"missing split directory: {split_dir}")
            continue
        counts: dict[str, int] = {}
        for class_name in CLASS_NAMES:
            class_dir = split_dir / class_name
            if not class_dir.is_dir():
                errors.append(f"missing class directory: {class_dir}")
                counts[class_name] = 0
                continue
            valid = 0
            for path in class_dir.iterdir():
                if not path.is_file():
                    continue
                try:
                    with Image.open(path) as image:
                        image.verify()
                    valid += 1
                except (OSError, ValueError):
                    errors.append(f"unreadable image: {path}")
            counts[class_name] = valid
            if valid == 0:
                errors.append(f"class has no readable images: {class_dir}")
        report["splits"][split] = counts

    report["errors"] = errors
    report["valid"] = not errors
    if errors:
        raise ValueError(json.dumps(report, indent=2))
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args(argv)
    try:
        report = audit_dataset(args.data_dir)
    except (FileNotFoundError, ValueError) as error:
        print(error)
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
