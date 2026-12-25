# QSafe deployment

The [deployment policy](lingbot_vla_v2_policy.py) uses LingBot-VLA 2.0 (`LingbotVLAV2Config`). The WebSocket client requests actions. To get per-arm risk predictions for the current observation as well, use the [in-process Python API](#3-per-arm-risk-predictions). Neither interface requires safety labels.

> Risk predictions are not an emergency stop. Real-robot operation requires independent safeguards and human supervision.

## 1. Checkpoint and normalization

Set `--model_path` to the HF export directory containing `*.safetensors`, not the DCP directory. For QSafe, the server checks the [risk class order and mapping](../docs/qsafe.md#5-checkpoints-and-inference) in `hf_ckpt/config.json` before loading weights. It looks for `lingbotvla_cli.yaml` three levels above the export. Preserve this layout when moving a checkpoint:

```text
<run>/
  lingbotvla_cli.yaml
  checkpoints/global_step_<N>/hf_ckpt/
```

- `QWEN3VL_PATH` overrides the tokenizer location recorded in `model.tokenizer_path`.
- Start the server from the repository root. `reset(robo_name)` reads `configs/robot_configs/<robo_name>.yaml`. Use the same feature mapping, camera order, and statistics as training.
- The server uses `data.norm_stats_file` from training, falling back to `norm_stats` in the robot YAML. If the file has moved, update the path or pass `robot_norm_path` to `LingbotVLAv2Server` in Python. See [normalization statistics](../lingbotvla/data/vla_data/README.md#normalization-stats).

## 2. WebSocket action server

Run the following on a GPU machine with the dependencies installed. Replace the example paths. The server listens on all network interfaces by default; use it only on a trusted network.

```bash
export QWEN3VL_PATH=/path/to/Qwen3-VL-4B-Instruct
python -m deploy.lingbot_vla_v2_policy \
  --model_path /path/to/run/checkpoints/global_step_200/hf_ckpt \
  --chunk_ret True --use_length 25 --port 8006 --use_compile True
```

With `--chunk_ret True`, each call runs inference and returns an action sequence. With `False`, the server caches a sequence and returns one step at a time. Keep `--use_length` at or below the training `chunk_size`; it must be positive in stepwise mode. `--use_bf16` is enabled by default and cannot be combined with `--use_fp32`. The first call may take longer with `torch.compile` enabled.

Call `reset` first. This [AgileX Cobot Magic](../configs/robot_configs/agilexcobotmagic.yaml) example expects three HWC RGB `uint8` images, `float32` arrays of length 12 for `arm_position` and 2 for `gripper_position`, and a task string `instruction`. For another robot, use its observation and action keys.

```python
from deploy.websocket_client_policy import WebsocketClientPolicy

client = WebsocketClientPolicy(host="gpu-host", port=8006)
client.reset("agilexcobotmagic")
observation = {
    "observation.images.camera_top": top_rgb,
    "observation.images.camera_wrist_left": left_rgb,
    "observation.images.camera_wrist_right": right_rgb,
    "observation.state.arm.position": arm_position,
    "observation.state.effector.position": gripper_position,
    "task": instruction,
}
result = client.infer(observation)
arm_actions = result["action.arm.position"]
gripper_actions = result["action.effector.position"]
```

The [server](websocket_policy_server.py) and [client](websocket_client_policy.py) exchange observations and actions using [MessagePack](msgpack_numpy.py). The server exposes `/healthz` and includes `server_timing` in responses. Errors arrive as text frames and the client raises `RuntimeError`. Configure heartbeats with `WEBSOCKET_PING_INTERVAL` and `WEBSOCKET_PING_TIMEOUT`.

## 3. Per-arm risk predictions

Use a complete [QSafe checkpoint](../docs/qsafe.md) and call the policy directly in the GPU process. `checkpoint_dir` points to the HF export and `observation` has the same fields as above.

```python
from deploy.lingbot_vla_v2_policy import LingbotVLAv2Server

policy = LingbotVLAv2Server(path_to_pi_model=checkpoint_dir, chunk_ret=True)
policy.reset("agilexcobotmagic")
result = policy.infer(observation, return_qsafe=True)
```

For a single observation, the result includes `_qsafe_logits` and `_qsafe_probs` of shape `[2, 3]`, and `_qsafe_classes` of shape `[2]`. A batch such as `{"batch": [obs_a, obs_b]}` adds a leading batch dimension. Arm order is `[left, right]`; class order is low, moderate, high.

`return_qsafe=True` is a Python argument, not a WebSocket observation field. It requires `chunk_ret=True` so predictions always describe the current observation rather than a cached action sequence.
