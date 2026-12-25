#!/usr/bin/env python3
# Copyright 2026 Ant Group Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Read-only, streaming risk label validation. No Torch, index or conversion required."""

import argparse
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Avoid importing the optional LeRobot/Torch dataset stack.
_spec = importlib.util.spec_from_file_location("qsafe_reader", ROOT / "lingbotvla/data/vla_data/safety_labels.py")
labels = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(labels)


def validate_dataset(root: Path, max_bytes: int = labels.DEFAULT_EPISODE_LABEL_MAX_BYTES) -> dict:
    """Validate all episodes sequentially and count arm-frames; never modify source files."""
    root = Path(root)
    try:
        info = json.loads((root / "meta/info.json").read_text())
        reader = labels.EpisodeSafetyLabels.from_dataset(root, info, max_bytes)
        counts = {arm: Counter() for arm in ("left", "right")}
        for episode in reader.episode_ids:
            for arm, values in reader.load_episode(episode).counts().items():
                counts[arm].update(values)
        counts["total"] = counts["left"] + counts["right"]
        report = {}
        for arm, values in counts.items():
            names = {name: values[str(i)] for i, name in enumerate(labels.RISK_CLASSES)}
            names["unknown"] = values["-1"]
            total = sum(names.values())
            report[arm] = {"counts": names, "fractions": {name: count / total for name, count in names.items()}}
        return {"dataset": str(root), "episodes": info["total_episodes"], "frames": info["total_frames"], "arm_frames": report}
    except (OSError, ValueError, TypeError, AttributeError, KeyError) as exc:
        raise labels.SafetyLabelError(f"Invalid QSafe dataset {root}: {exc}") from exc


def dataset_roots(source: Path):
    """Accept a dataset directory or the training manifest: '<robot_name> <dataset_path>'.

    Relative dataset paths, like training, resolve from the working directory.
    """
    if source.is_dir():
        yield source
        return
    found = False
    with source.open() as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            fields = line.strip().split(" ")
            if len(fields) != 2 or not all(fields):
                raise labels.SafetyLabelError(
                    f"Invalid manifest line {source}:{number}; expected robot_name dataset_path"
                )
            found = True
            yield Path(fields[1])
    if not found:
        raise labels.SafetyLabelError(f"Empty manifest: {source}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Dataset root or datasets.txt training manifest")
    parser.add_argument("--max-bytes", type=int, default=labels.DEFAULT_EPISODE_LABEL_MAX_BYTES)
    args = parser.parse_args(argv)
    try:
        if args.max_bytes <= 0:
            raise labels.SafetyLabelError("--max-bytes must be positive")
        for root in dataset_roots(args.source):
            print(json.dumps(validate_dataset(root, args.max_bytes), ensure_ascii=False))
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
