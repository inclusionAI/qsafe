# Training Configuration Guide

Run from the repository root. Choose [AgileX post-training](real_robot/agilexcobotmagic_example.yaml) or [SafeRobo mixed training](real_robot/saferobo.yaml). Both use the same [robot mappings](../robot_configs/). Create your training lists, statistics, and run-specific YAMLs locally. With `train.use_qsafe: true`, every episode needs [risk labels](../../docs/qsafe.md).

| Directory | Contents |
| --- | --- |
| `configs/vla/real_robot/` | AgileX and SafeRobo training templates |
| `configs/robot_configs/` | One field mapping per robot ID, with optional `norm_stats` |
| `assets/models/` | Local base weights, tokenizer, and teacher models |
| `assets/training_data/` | Local dataset lists; example templates are in `assets/training_data/examples/` |
| `assets/norm_stats/` | Local statistics: `agilex_example.json` for post-training and `saferobo/<robot_id>.json` for mixed training |
| `configs/vla/norm_compute/` | [Normalization config](norm_compute/post_data.yaml) for `scripts/compute_norm_stats.py` only |

## Single-dataset post-training

The [AgileX template](real_robot/agilexcobotmagic_example.yaml) points to the [example dataset list](../../assets/training_data/examples/agilex_example.txt). Replace its `/path/to/...` placeholder, or override `data.train_path` with a local list prepared as in the [AgileX example](../../README.md#single-dataset-post-training). The template uses `data.data_name: multi` even for a one-line list. To use a directory directly instead, set `data.data_name: agilexcobotmagic` and `data.train_path` to the dataset root. Keep `data.norm_stats_file` pointing to the statistics for that dataset.

## SafeRobo mixed training

The [SafeRobo template](real_robot/saferobo.yaml) uses `data_name: multi` with four comma-separated example dataset lists under `assets/training_data/examples/saferobo/`. Replace their `/path/to/...` placeholders, or override `data.train_path` with local lists. Each [robot mapping](../robot_configs/) selects its own `norm_stats`. Leave `data.norm_stats_file`, `train.align_params.video.effective_fps`, and `train.align_params.video.fps` unset so robots can use different statistics and frame rates.

To keep local lists out of version control, copy the examples first:

```bash
mkdir -p assets/training_data/saferobo assets/norm_stats/saferobo
for robot in agilexcobotmagic galaxear1lite galaxear1pro agibotg1; do
  list="assets/training_data/saferobo/$robot.txt"
  test -f "$list" || cp "assets/training_data/examples/saferobo/$robot.txt" "$list"
done
# Replace the /path/to/... placeholders in the lists you use.
```

Create one [two-column list](../../lingbotvla/data/vla_data/README.md#multiple-datasets) per robot. Name each file `<robot_id>.txt`, using the same ID in the first column of each line. For example, `agibotg1.txt` might contain `agibotg1 /data/saferobo/task_a`. Validate each list separately and compute matching statistics:

```bash
for robot in agilexcobotmagic galaxear1lite galaxear1pro agibotg1; do
  list="assets/training_data/saferobo/$robot.txt"
  python3 scripts/validate_qsafe_labels.py "$list" || break
  CUDA_VISIBLE_DEVICES=0 bash train.sh scripts/compute_norm_stats.py configs/vla/norm_compute/post_data.yaml \
    --data.train_path "$list" --data.norm_path "assets/norm_stats/saferobo/$robot.json" \
    --train.chunk_size 50 || break
done
```

Check the [model and teacher paths](../../README.md#model-download) and choose a fresh output directory. The template uses one epoch of Muon with cosine decay from `5e-5` to `1e-7`. Its global batch is 256, not the report's 4,096.

Run with the template's example lists (after editing them in place), or override `data.train_path` to use copied local lists:

```bash
bash train.sh tasks/vla/train_lingbotvla.py configs/vla/real_robot/saferobo.yaml \
  --data.train_path assets/training_data/saferobo/agilexcobotmagic.txt,assets/training_data/saferobo/galaxear1lite.txt,assets/training_data/saferobo/galaxear1pro.txt,assets/training_data/saferobo/agibotg1.txt
```

## Launch and logging

`train.sh` starts one process per visible GPU by default. Set `CUDA_VISIBLE_DEVICES` to select GPUs or `NPROC_PER_NODE` to override the process count. For multiple nodes, set the same `NNODES`, `MASTER_ADDR`, and `MASTER_PORT` on every node and a different `NODE_RANK` starting at zero. Run the same command on each node.

Each launch writes a unique log per node under `outputs/logs/` (`TRAIN_LOG_DIR`). Rank zero writes TensorBoard events to `<train.output_dir>/runs/` unless `TENSORBOARD_LOG_DIR` is set. Store host-specific paths in an ignored `*.local.yaml` file.

## Parameter Reference

### QSafe

For `model.config_key: LingbotVLAV2Config`, set `train.use_qsafe: true` to train the two risk heads. Each sample supplies the current frame’s left and right labels. Explicit unknowns are excluded from risk loss only.

| Training field | Both templates | Meaning |
| --- | --- | --- |
| `qsafe_tokens_per_arm` | `4` | Number of learnable queries per arm. |
| `qsafe_loss_mode` | `class_balanced` | Default: average the mean cross-entropy of each class present in the global optimizer step. `raw` instead averages over all valid arm labels. |
| `arm_phase_loss_weight` | `0.05` | Multiplier applied once to the risk loss. |
| `qsafe_init_from_base` | `true` | Initialize new safety parameters on a base model without them. Set to `false` for a complete QSafe checkpoint with matching per-arm risk metadata. |

### Model

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `model_path` | str | — | Path to pre-trained VLA model weights. |
| `tokenizer_path` | str | - | Path to VLM. |
| `post_training` | bool | `false` | Enable post-training mode. |
| `adanorm_time` | bool | `false` | Add the time embedding to AdaNorm in the action expert. |
| `config_key` | str | `"LingbotVLAConfig"` | Model config registry key. LingBot-VLA 2.0 uses `"LingbotVLAV2Config"`. |
| `moe_implementation` | str | `None` | MoE implementation. LingBot-VLA 2.0 uses `"fused"` in the provided configs. |

### Data

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `data_name` | str | — | Robot config name for a single dataset, or `"multi"` when `train_path` points to a dataset list. Must be consistent with normalization statistics. |
| `train_path` | str | — | Local LeRobot dataset directory, or one or more comma-separated list paths when `data_name: multi`. |
| `robot_config_root` | str | — | Directory containing robot config YAML files, for example `configs/robot_configs`. |
| `joints` | List[Dict] | — | Max dim of each named joints in data. |
| `cameras` | List[str] | — | Camera names in data. |
| `prompt_type` | str | `"global"` | Prompt type: `"global"` or `"subtask"`. |
| `norm_type` | List[Dict[str, str]] | — | Per-joint normalization type used by `train_lingbotvla.py`. Each joint type in `data.joints` that appears in states/actions should have one entry, for example `[{arm.position: bounds_99_woclip}, {effector.position: bounds_99_woclip}]`. Options include `"meanstd"`, `"bounds_98"`, `"bounds_99"`, `"bounds_98_woclip"`, `"bounds_99_woclip"`, `"std"`, `"minmax"`, `"minmax_woclip"`, `"sincos"`, and `"identity"`. |
| `norm_stats_file` | str | — | Shared normalization JSON. Omit it when each robot mapping supplies its own `norm_stats`. |
| `use_future_image` | bool | `false` | Load future image frames for native-depth/future-video training. |

### Batch size and gradient accumulation

Both templates use FSDP2. Leave `data_parallel_replicate_size` and `data_parallel_shard_size` unset to use one replica group sharded across all data-parallel ranks. With the default [launch settings](#launch-and-logging), that means one rank per GPU across all nodes.

`global_batch_size = micro_batch_size × data_parallel_size × gradient_accumulation_steps`

The trainer computes the global batch size if you omit it. Both templates set it to `256`, so the trainer rejects a mismatch rather than adjusting accumulation automatically. Choose settings for the **total** GPU count:

| GPUs | `micro_batch_size` | `gradient_accumulation_steps` | `global_batch_size` |
| ---: | ---: | ---: | ---: |
| 2 | 32 | 4 | 256 |
| 4 | 32 | 2 | 256 |
| 8 (template defaults) | 32 | 1 | 256 |
| 16 | 16 | 1 | 256 |

For example, on a single node with four GPUs:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash train.sh tasks/vla/train_lingbotvla.py configs/vla/real_robot/saferobo.yaml \
  --train.gradient_accumulation_steps 2
```

The same overrides work for AgileX. If a microbatch exceeds GPU memory, halve `micro_batch_size` and double `gradient_accumulation_steps` to keep the global batch unchanged.

### Train — Training Duration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `num_train_epochs` | int | `None` | Number of training epochs. If `None`, trains indefinitely until `max_steps`. |
| `max_steps` | int | `None` | Global maximum number of update steps. If `None`, trains until all epochs complete. |

**How training duration is controlled:**

`num_train_epochs` and `max_steps` jointly control when training stops. At least one must be specified.

- **Only `max_steps`**: set `num_train_epochs` to `None`. Training runs across epochs indefinitely and stops at `max_steps`.
  ```yaml
  max_steps: 20000
  # num_train_epochs: not set → runs until 20000 steps
  ```

- **Only `num_train_epochs`**: set `max_steps` to `None`. Training runs for the specified number of epochs.
  ```yaml
  num_train_epochs: 69
  # max_steps: not set → runs all 69 epochs
  ```

- **Both specified**: training stops at whichever limit is reached first.
  ```yaml
  num_train_epochs: 69
  max_steps: 20000
  # stops at 20000 steps even if 69 epochs are not finished
  ```
> **Note:** When training stops at `max_steps`, a checkpoint is always saved automatically.

### Train — Other Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `optimizer` | str | `"adamw"` | Optimizer type. Supported values are `"adamw"`, `"anyprecision_adamw"`, and `"muon"`. Set `optimizer: muon` or pass `--train.optimizer muon` to enable the Muon optimizer. |
| `loss_type` | str | `"fm"` | Loss function. `"fm"` for MSE flow-matching, `"L1_fm"` for L1 flow-matching. |
| `data_parallel_mode` | str | `"ddp"` | Distributed data parallel strategy. Options: `"ddp"`, `"fsdp1"`, `"fsdp2"`. |
| `enable_gradient_checkpointing` | bool | `false` | Enable gradient checkpointing to reduce GPU memory usage. Keep it `true` on memory-constrained GPUs; set it to `false` when VRAM is sufficient for faster training. |
| `precompute_grid_thw` | bool | `false` | Precompute and cache fixed-resolution `grid_thw` derived tensors. |
| `vlm_causal` | bool | `false` | Use causal attention for image and language tokens in the VLM. |
| `vlm_fsdp` | bool | `false` | Apply FSDP2 to the VLM. |
| `attention_implementation` | str | `"flex"` | VLA attention implementation. Supported values include `"flex"`, `"flex_cached"`, and `"eager"`. |
| `use_compile` | bool | `false` | Enable `torch.compile` for training acceleration. |
| `ckpt_manager` | str | `"dcp"` | Checkpoint backend. Options: `"dcp"` (PyTorch Distributed Checkpoint), `"bytecheckpoint"`. |
| `enable_fp32` | bool | `false` | Use float32 precision for the action expert. |
| `enable_resume` | bool | `false` | Automatically resume training from the latest checkpoint in `output_dir`. |

### Train — MoE Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `use_moe` | bool | `false` | Enable MoE. |
| `token_moe_layers` | List[int] | `None` | Layer indices for token-level routing MoE. LingBot-VLA 2.0 configs use layers `0..35`. |
| `token_num_experts` | int | `32` | Number of experts per token-level MoE layer. |
| `token_top_k` | int | `1` | Top-k experts selected per token. |
| `token_moe_intermediate_size` | int | `256` | Intermediate size for token-level MoE expert FFN. |
| `token_shared_intermediate_size` | int | `256` | Intermediate size for token-level shared expert FFN. |
| `bias_update_speed` | float | `0.001` | Bias update speed for loss-free MoE load balancing. |
| `router_activation` | str | `"softmax"` | Router activation function, for example `"softmax"` or `"sigmoid"`. |
| `routed_scaling_factor` | float | `1.0` | Scaling factor applied to routing weights after normalization. |
| `use_shared_expert_gate` | bool | `true` | Use sigmoid gate on shared expert output. |
| `use_moe_expert_lr` | bool | `false` | Apply scaled learning rate to MoE routed experts. |

### Train — Native Depth / Future Video Parameters

`align_params` is a nested dictionary used by the native-depth LingBot-VLA 2.0 configs. The most important fields are listed below; see `docs/config/lingbotvla_config_doc.md` for the full argument table.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `align_params.mode` | str | `"query"` | Alignment mode. |
| `align_params.num_task_tokens` | int | `8` | Number of task/query tokens. |
| `align_params.depth_loss_weight` | float | `0.004` | Current-depth loss weight. |
| `align_params.future_depth_loss_weight` | float | `0.004` | Future-depth loss weight. |
| `align_params.use_future_video` | bool | `true` | Enable future-video/DINO supervision. |
| `align_params.visual_steps` | int | `5000` | Visual logging interval. |
| `align_params.depth.moge_path` | str | — | Path to MoGe weights. |
| `align_params.depth.morgbd_path` | str | — | Path to MoRGBD/LingBot-Depth weights. |
| `align_params.depth.use_future_depth` | bool | `true` | Enable future-depth targets. |
| `align_params.depth.block_future_depth_to_action` | bool | `true` | Block gradients from future-depth branch to action branch. |
| `align_params.depth.future_depth_head_type` | str | `"resampler"` | Future-depth head type. |
| `align_params.depth.detach_future_image_feats` | bool | `true` | Detach future image features for the future-depth branch. |
| `align_params.video.ckpt_path` | str | — | Path to video-DINO teacher checkpoint. |
| `align_params.video.config_path` | str | — | Path to video-DINO teacher config. |
| `align_params.video.attention_mode` | str | `"flex_block_causal"` | Video teacher attention mode. |
| `align_params.video.num_future_frames` | int | `1` | Number of future frames. |
| `align_params.video.use_warmup_frame` | bool | `true` | Keep DINO teacher input as `[warmup current, current, future]`. |
| `align_params.video.future_video_loss_weight` | float | `0.004` | Future-video loss weight. |
| `align_params.video.use_patch_loss` | bool | `true` | Enable DINO patch alignment. |
| `align_params.video.use_current_patch_loss` | bool | `true` | Enable current-frame DINO patch alignment. |
