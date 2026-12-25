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

"""Shared QSafe defaults and per-arm risk metadata for training and deployment."""

RISK_CLASSES = ("low_risk", "moderate_risk", "high_risk")
DEFAULT_QSAFE_LOSS_MODE = "class_balanced"


def label_metadata():
    """Derived checkpoint metadata, not configurable vocabulary/mapping options."""
    return {
        "qsafe_label_mode": "per_arm_risk",
        "qsafe_class_names": list(RISK_CLASSES),
        "qsafe_raw_to_target": [0, 1, 2],
        "qsafe_mapping_version": 1,
    }


def validate_label_metadata(config):
    """Reject absent or incompatible vocabulary, including same-shaped old heads."""
    expected = label_metadata()
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"QSafe requires explicit per-arm risk metadata in the checkpoint: {key}={value!r}")
    return expected


def validate_resume_contract(checkpoint_dir):
    """Validate semantics before restoring distributed model/optimizer state."""
    import json
    from pathlib import Path

    root = Path(checkpoint_dir)
    for path in (root / "qsafe_contract.json", root / "hf_ckpt" / "config.json"):
        if path.is_file():
            validate_label_metadata(json.loads(path.read_text()))
            return
    raise ValueError(f"Resuming QSafe training requires per-arm risk metadata: {root}")


def save_qsafe_contract(checkpoint_dir, config):
    """Write metadata; caller MUST restrict this to global rank zero."""
    import json
    from pathlib import Path

    metadata = validate_label_metadata(vars(config))
    for key in ("qsafe_loss_mode", "arm_phase_loss_weight", "qsafe_init_seed"):
        metadata[key] = getattr(config, key)
    (Path(checkpoint_dir) / "qsafe_contract.json").write_text(json.dumps(metadata, indent=2))
