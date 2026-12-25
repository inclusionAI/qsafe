# QSafe Data Preparation

Use one local dataset directory or a list of datasets with `data.data_name: multi`. Run all commands from the repository root.

## 1. Prepare LeRobot Dataset

For QSafe, use a **local LeRobot v2.1 dataset** with `data/`, `videos/`, `meta/info.json`, `meta/episodes.jsonl`, and one [risk label file](../../../docs/qsafe.md) per episode. Point to the dataset root, not `meta/` or `safety_labels/`. The [QSafe loader](base_dataset.py) reads `meta/episodes.jsonl` even if the installed LeRobot library supports v3.0. A standard v3.0 export alone is not sufficient.

The [environment script](../../../tools/create_train_env.sh) pins LeRobot `0.3.3` for its v2.1 reader. If a video feature has a null `shape` in `meta/info.json`, QSafe reads the dimensions from the first video without changing the source dataset.

The [label validator](../../../scripts/validate_qsafe_labels.py) reads JSON directly. It checks annotations, not whether your LeRobot installation can load the dataset. Use normalization as the next check. Disabling `train.use_qsafe` removes the safety-label requirement, not the need for a compatible data reader.

## 2. Prepare Dataset Input

### Single Dataset, Default

For one LeRobot dataset, set `data.data_name` to the robot config name and `data.train_path` to the absolute path of the local directory.

For example, use the [AgileX Cobot Magic mapping](../../../configs/robot_configs/agilexcobotmagic.yaml) with the following fields in your training YAML:

```yaml
data:
  datasets_type: vla
  data_name: agilexcobotmagic
  train_path: /path/to/lerobot_dataset
  robot_config_root: ./configs/robot_configs
```

### Multiple Datasets

Set `data.data_name: multi` and point `data.train_path` to a text file or several comma-separated text files. Each non-empty line contains the robot mapping name and one dataset root. A one-line list is also valid, as in the [single-dataset training example](../../../configs/vla/real_robot/agilexcobotmagic_example.yaml).

Example `assets/training_data/datasets.local.txt`:

```text
agilexcobotmagic /path/to/lerobot_task_a
agilexcobotmagic /path/to/lerobot_task_b
```

`MultiVLADataset` creates one `VLADataset` per line and concatenates them at runtime. Use exactly one space between the columns, no spaces in paths, and no comment lines. Blank lines are skipped. Relative paths resolve from the working directory, not the list's directory. All entries must fit the training configuration's joint dimensions and camera names.

## 3. Prepare Robot Config

The loader looks up `<robot_config_root>/<robot_name>.yaml`. The name comes from `data.data_name` for a single directory or from the first column of each manifest line for `multi`.

The [AgileX mapping](../../../configs/robot_configs/agilexcobotmagic.yaml) uses the observation and action keys directly. It predicts state-relative arm positions (`subtract_state: true`) and absolute gripper positions (`subtract_state: false`).

### States

`states` maps raw observation keys to unified state features. Multiple slices from the same raw tensor are concatenated in order.

For example, if both arms and grippers share one 14-dimensional state tensor, map its slices as follows:

```yaml
states:
  - observation.state.arm.position:
      origin_keys:
        - observation.state:       # left arm joints [0:6)
            start: 0
            end: 6
        - observation.state:       # right arm joints [7:13)
            start: 7
            end: 13

  - observation.state.effector.position:
      origin_keys:
        - observation.state:       # left gripper [6:7)
            start: 6
            end: 7
        - observation.state:       # right gripper [13:14)
            start: 13
            end: 14
```

This means:

| Unified State | Raw Slices | Total Dim |
|---|---|---|
| `observation.state.arm.position` | `[0:6)` + `[7:13)` | 12 |
| `observation.state.effector.position` | `[6:7)` + `[13:14)` | 2 |

### Actions

`actions` has the same structure as `states`, but maps raw action tensors to unified action features. `subtract_state: False` means the model learns absolute actions instead of state-relative deltas.

For a packed action tensor with the same layout:

```yaml
actions:
  - action.arm.position:
      origin_keys:
        - action:
            start: 0
            end: 6
        - action:
            start: 7
            end: 13
      subtract_state: False

  - action.effector.position:
      origin_keys:
        - action:
            start: 6
            end: 7
        - action:
            start: 13
            end: 14
      subtract_state: False
```

### Images

`images` maps raw camera keys to the unified camera names declared in the VLA training config.

For example, to rename camera inputs:

```yaml
images:
  - observation.images.camera_top:
      origin_keys: observation.images.cam_high
  - observation.images.camera_wrist_left:
      origin_keys: observation.images.cam_left_wrist
  - observation.images.camera_wrist_right:
      origin_keys: observation.images.cam_right_wrist
```

If a raw key already matches the target key, use the short form:

```yaml
images:
  - observation.images.camera_top
```

### Normalization Stats

Statistics are dataset-specific and are **not bundled**. For datasets sharing one statistics file, set:

```yaml
data:
  norm_stats_file: assets/norm_stats/agilex_example.json
```

Path priority is: explicit `FeatureTransform(norm_stats_path=...)` > `data.norm_stats_file` > `norm_stats` in the robot YAML. Missing paths or files raise an error; normalization is not silently disabled.

For SafeRobo, omit `data.norm_stats_file` so each robot YAML selects `assets/norm_stats/saferobo/<robot_id>.json` via `norm_stats`. The explicit file in the single-dataset example overrides this default, so the two runs can share the AgileX feature mapping without sharing statistics. Run from the repository root. QSafe hashes each statistics file used.

With `data_name: multi`, `train_path` can be a comma-separated string such as `assets/training_data/saferobo/agilexcobotmagic.txt,assets/training_data/saferobo/agibotg1.txt`. For mixed frame rates, omit `train.align_params.video.effective_fps` and `fps` to use each sample's video timing.

Deployment must use the same statistics and mapping as training.

### Consistency With VLA Training Config

- Declare each mapped `observation.state.<joint_type>` and `action.<joint_type>` in `data.joints`. Each dimension must fit the concatenated raw slices. Keep the full joint layout expected by the model, including unused padding dimensions.
- Declare each mapped `observation.images.<camera_name>` in `data.cameras`.
- For end-effector pose features, use absolute actions (`subtract_state: false`); relative rotation is not supported.

## 4. Compute Normalization Statistics

Statistics are not bundled. Use the [normalization config](../../../configs/vla/norm_compute/post_data.yaml) with the same robot mapping and action chunk size as training. These commands read the dataset and use the training launcher.

For one directory:

```bash
bash train.sh scripts/compute_norm_stats.py configs/vla/norm_compute/post_data.yaml \
  --data.data_name agilexcobotmagic \
  --data.train_path /path/to/lerobot_dataset \
  --data.norm_path assets/norm_stats/agilex_example.json \
  --train.chunk_size 50
```

For a list, the normalization config already sets `data.data_name: multi`:

```bash
bash train.sh scripts/compute_norm_stats.py configs/vla/norm_compute/post_data.yaml \
  --data.robot_name agilexcobotmagic \
  --data.train_path assets/training_data/datasets.local.txt \
  --data.norm_path assets/norm_stats/agilex_example.json \
  --train.chunk_size 50
```

Without `--data.robot_name`, the input lists must contain just one robot name. For SafeRobo, [run once per robot](../../../configs/vla/Training_Config.md#saferobo-mixed-training) with its own list and `--data.norm_path`, using the same `--data.robot_config_root` as training.

## 5. Training

Use the [training configuration guide](../../../configs/vla/Training_Config.md) to choose between single-dataset post-training and SafeRobo mixed training. Check the paths in your local YAML before launching. With `train.use_qsafe: true`, every episode in every listed root must have its own safety JSON.
