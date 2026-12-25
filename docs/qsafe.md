# QSafe: per-arm risk training

QSafe predicts the current risk level for each arm independently. The risk labels are `0` (`low_risk`), `1` (`moderate_risk`), and `2` (`high_risk`). The paper's `L0`/`L1`/`L2` notation maps to `risk_id` `0`/`1`/`2` in that order. An explicit unknown masks the risk loss for that arm and frame only. It does not affect action learning or auxiliary losses.

## 1. Dataset and annotations

Start with a local LeRobot v2.1 dataset, a robot mapping, and normalization statistics. The [environment script](../tools/create_train_env.sh) installs the v2.1 reader.

With `train.use_qsafe: true`, add **one JSON file per episode** under `meta/safety_labels/`:

```text
dataset/
  data/...
  videos/...
  meta/
    info.json
    episodes.jsonl
    ...
    safety_labels/
      episode_000000.json
      episode_000001.json
      ...
```

No label conversion, separate index, or class mapping file is required. The reader ignores `schema_version` if present. Do not omit a file, arm, or interval to represent an unknown risk.

This example covers six frames at 30 fps. Both endpoints are inclusive and frame numbering starts at zero.

```json
{
  "frame_interval": "zero_based_inclusive",
  "episode_index": 0,
  "length": 6,
  "fps": 30,
  "left": {
    "n_periods": 3,
    "safety_periods": [
      {"start_frame": 0, "end_frame": 1, "risk_id": 0, "risk_valid": true, "type": "low_risk"},
      {"start_frame": 2, "end_frame": 3, "risk_id": 1, "risk_valid": true, "type": "moderate_risk"},
      {"start_frame": 4, "end_frame": 5, "risk_id": 2, "risk_valid": true, "type": "high_risk"}
    ]
  },
  "right": {
    "n_periods": 1,
    "safety_periods": [
      {"start_frame": 0, "end_frame": 5, "risk_id": null, "risk_valid": false, "type": null}
    ]
  }
}
```

- `episode_index`, `length`, and `fps` must match the dataset metadata.
- Episode IDs in `meta/episodes.jsonl` must be nonnegative and strictly increasing. They may start above zero or have gaps. Keep the original IDs in Parquet, video, and label filenames.
- For each arm, `safety_periods` must cover `[0, length - 1]` in order, with no gaps or overlaps. `n_periods` must equal the number of intervals.
- For a known risk, set `risk_valid: true` and use the matching `risk_id` and `type` from the class list above.
- For an unknown risk, set all three fields: `risk_valid: false`, `risk_id: null`, and `type: null`.
- Extra fields describing the annotation or its source are ignored.

## 2. Training configuration

Add these fields to the `train` section of a `LingbotVLAV2Config` training YAML. This is a fragment, not a complete configuration.

```yaml
train:
  use_qsafe: true
  qsafe_loss_mode: class_balanced  # Default; use raw for an unbalanced mean
  arm_phase_loss_weight: 0.05
  qsafe_init_from_base: true       # Only for a base model without QSafe weights
```

When QSafe is enabled, both `train.align_params.depth.block_future_depth_to_action` and `train.align_params.video.block_suffix_to_future_video` must be `false`. These flags control whether suffix state/action tokens can attend to future-depth or future-video query representations; they do not disable the auxiliary branches or their losses. The model rejects `true` values in QSafe mode because blocking only the direct suffix-to-future edge would not define a complete transitive attention separation through the QSafe query block.

The defaults are `train.qsafe_tokens_per_arm: 4`, `train.qsafe_head_hidden_size: 256`, `train.qsafe_init_seed: 0`, and `data.qsafe_label_max_bytes: 1048576`. With `train.use_qsafe: false`, the loader does not read safety labels or require the label directory.

Run from the repository root. Both [training templates](../configs/vla/real_robot/) use a global batch of 256. Adjust the [batch and accumulation settings](../configs/vla/Training_Config.md#batch-size-and-gradient-accumulation) for your GPU count. Keep [robot mappings](../configs/robot_configs/) separate from training settings.

- **[Single-dataset post-training](../README.md#single-dataset-post-training):** The AgileX example uses `assets/training_data/agilex_example.txt` and `assets/norm_stats/agilex_example.json` for ten epochs.
- **[SafeRobo mixed training](../configs/vla/Training_Config.md#saferobo-mixed-training):** `saferobo.yaml` uses one dataset list per robot for one epoch. Each robot mapping selects `assets/norm_stats/saferobo/<robot_id>.json`. Video timing follows each sample's frame rate and action horizon.

Generate or supply [normalization statistics](../lingbotvla/data/vla_data/README.md#normalization-stats) before training. QSafe records hashes of the manifests and statistics it uses in `qsafe_data_provenance.json`.

## 3. Labels, loss, and metrics

Each sample supplies the current frame’s labels in `[left, right]` order. The `phase` in the tensor names is retained for compatibility.

| Tensor | Type and shape | Meaning |
| --- | --- | --- |
| `arm_phase_labels` | `int64 [B, 2]` | Risk IDs `0`, `1`, or `2`; `-1` denotes unknown. |
| `arm_phase_valid_mask` | `bool [B, 2]` | Must equal `arm_phase_labels >= 0`. |
| Risk logits | `float [B, 2, 3]` | Scores for low, moderate, and high risk, in that order. |

Both labels and masks are required, even when a batch or rank contains only unknowns. The [loss](../lingbotvla/models/vla/lingbot_vla/qsafe.py) uses counts from **all data-parallel ranks and accumulated microbatches in one optimizer step**:

- **`class_balanced` (default):** Pool valid labels from both arms. Compute the mean cross-entropy for each class present, then average those means equally. With all three classes present, each contributes one third; with two, each contributes half. This does not resample the batch.
- **`raw`:** Average cross-entropy over all valid arm-frame labels, regardless of class.

If all labels are unknown, the risk loss is zero and stays connected to the computation graph without contributing classification gradients. `arm_phase_loss_weight` scales the risk loss once, independently of class balancing.

The training log reports the weighted `Qsafe_Loss`. TensorBoard exposes `arm_phase/loss_used` before weighting and `arm_phase/loss_weighted` after weighting. The trainer also reports per-class cross-entropy and support, valid and unknown counts, and per-arm confusion matrices, precision, recall, and F1. Check support before interpreting a zero metric.

## 4. Loading and validation

At initialization, the [reader](../lingbotvla/data/vla_data/safety_labels.py) checks that every episode in `meta/episodes.jsonl` has a label file. It validates the file contents when sampling a frame and does not cache the labels. Missing or malformed files raise an error; the loader never skips the episode or substitutes an unknown label. The default 1 MiB limit applies to each JSON file, not to total process memory.

To check all episodes before training, run either command from the repository root. No model or GPU is required.

```bash
python3 scripts/validate_qsafe_labels.py /absolute/path/to/dataset
python3 scripts/validate_qsafe_labels.py /absolute/path/to/datasets.txt
```

Each manifest line is `<robot_name> <dataset_path>`, separated by one space. Relative paths resolve from the working directory. Pass one manifest at a time and use `--max-bytes` if you changed the training limit.

The read-only validator reports counts and fractions for each class and unknowns, separately for each arm and for both combined. Check the exit status: a later dataset may fail after earlier reports have been printed.

## 5. Checkpoints and inference

- **Base initialization:** Set `train.qsafe_init_from_base: true` only when the base model has no QSafe weights. The loader initializes the entire QSafe module and strictly loads the other weights without advancing the shared random number generator for QSafe initialization.
- **Trained QSafe model:** Set `train.qsafe_init_from_base: false`. The training loader requires complete QSafe weights and matching `per_arm_risk` metadata. A three-channel output alone does not establish compatibility. The class names and mapping are [checkpoint metadata](../lingbotvla/utils/qsafe_contract.py), not training options.
- **Resume:** Point `train.load_checkpoint_path` to the DCP directory `checkpoints/global_step_<N>/`. The trainer checks `qsafe_contract.json` or `hf_ckpt/config.json` before restoring training state.
- **Deployment:** Use that step’s `hf_ckpt/` directory, including `config.json` with the per-arm risk metadata. Set `train.save_hf_weights: true` and confirm the export succeeded. A saved DCP checkpoint alone is not an HF export.
- **Inference:** No safety labels are required. `sample_actions(return_qsafe=True)` returns actions and `[B, 2, 3]` risk logits. The default call returns actions only. See the [deployment guide](../deploy/README.md).
