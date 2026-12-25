<h1 align="center">QSafe: Policy Training with SafeRobo</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2612.35137"><img src="https://img.shields.io/badge/Paper-arXiv-B31B1B" alt="SafeRobo paper (arXiv)"></a>
  <a href="https://www.inclusion-ai.org/SafeRobo"><img src="https://img.shields.io/badge/Project-Website-2563EB" alt="SafeRobo project website"></a>
  <a href="https://huggingface.co/datasets/inclusionAI/SafeRobo"><img src="https://img.shields.io/badge/Dataset-Hugging%20Face-FFD21E?logo=huggingface" alt="SafeRobo dataset on Hugging Face"></a>
  <a href="https://www.modelscope.cn/datasets/inclusionAI/SafeRobo"><img src="https://img.shields.io/badge/Dataset-ModelScope-7057D9" alt="SafeRobo dataset on ModelScope"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-27864A" alt="Code license: Apache 2.0"></a>
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#saferobo-dataset">Dataset</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#training">Training</a> ·
  <a href="#deployment">Deployment</a> ·
  <a href="#real-robot-results">Results</a> ·
  <a href="#citation">Citation</a>
</p>

## Overview

**QSafe** is a vision–language–action policy that learns when each arm should slow down, stop, and resume a task. This repository provides the training and deployment code for [*SafeRobo: Real-World Data for Training Generalist Robots in Safe Manipulation*](https://arxiv.org/abs/2612.35137).

QSafe adds **eight learnable safety queries** to [LingBot-VLA 2.0](https://github.com/robbyant/lingbot-vla-v2) by default. For each arm, QSafe averages four query representations and passes the result to a separate [risk classifier](lingbotvla/models/vla/lingbot_vla/qsafe.py). The [action expert](lingbotvla/models/vla/lingbot_vla/modeling_lingbot_vla_v2.py) attends to the same queries during denoising, rather than taking commands from the classifier.

Across [five real-robot tasks](#real-robot-results), continued pretraining on SafeRobo improved QSafe’s mean Safety-Response Correctness (SRC) from **32.62% to 72.50%**.

<p align="center">
  <img src="assets/qsafe_architecture.png" width="86%" alt="QSafe safety queries feed per-arm risk heads and the action expert.">
</p>

## SafeRobo Dataset

SafeRobo contains **500 hours** of multiview video and robot actions across AGIBOT G1, AgileX Cobot Magic, Galaxea R1 Lite, and Galaxea R1 Pro. The dataset spans **45 task types** and **14,924 unique instructions**. All **38,148 trajectories** include [per-arm risk annotations](#data-preparation). The dataset is available on [Hugging Face](https://huggingface.co/datasets/inclusionAI/SafeRobo) and [ModelScope](https://www.modelscope.cn/datasets/inclusionAI/SafeRobo).

<p align="center">
  <a href="assets/saferobo_overview.jpg">
    <img src="assets/saferobo_overview.jpg" width="75%" alt="A montage of SafeRobo demonstrations across four robot platforms and three safety scenarios.">
  </a>
</p>

*SafeRobo covers three scenarios: bare-hand interference, interference from hand-held objects, and avoidance of non-target obstacles.*

## Installation

Run from the repository root on a CUDA machine with Conda and FFmpeg shared libraries available. The [setup script](tools/create_train_env.sh) installs Python 3.12, PyTorch 2.8.0, FlashAttention 2.8.3, and LeRobot 0.3.3 for [v2.1 datasets](lingbotvla/data/vla_data/README.md#1-prepare-lerobot-dataset).

```bash
bash tools/create_train_env.sh --env-name qsafe
conda activate qsafe
```

## Model Download

[train.sh](train.sh) runs offline. Place the following resources under `assets/models/` as shown in the [training templates](configs/vla/real_robot/), or update the paths in a local YAML. SafeRobo data and trained QSafe weights are not bundled.

| Configuration | Local resource |
| :--- | :--- |
| `model.model_path` | [LingBot-VLA 2.0 base model](https://huggingface.co/robbyant/lingbot-vla-v2-6b) directory with `config.json`, `model.safetensors.index.json`, and all weight shards |
| `model.tokenizer_path` | [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) directory; keep `Qwen3-VL` in the path |
| `train.align_params.depth` | [MoGe-2](https://huggingface.co/microsoft/moge-2-vitb-normal) and [LingBot-Depth](https://huggingface.co/robbyant/lingbot-vla-v2-6b/tree/main/depth) weights |
| `train.align_params.video` | [DINO-Video](https://huggingface.co/robbyant/lingbot-vla-v2-6b/tree/main/dino_video) teacher weights and config |

## Training

Both training examples use the Muon optimizer. See [Training Configuration](configs/vla/Training_Config.md#batch-size-and-gradient-accumulation) to adjust batch size and gradient accumulation for your GPU count. Use a fresh `train.output_dir` for each new run.

By default, `class_balanced` pools valid labels from both arms across one optimizer step, including all data-parallel ranks and accumulated microbatches. It averages cross-entropy within each risk class present, then averages those means equally. Both templates weight this loss by `0.05`.

### Data preparation

Each line in a training list selects a **whole LeRobot v2.1 dataset directory**, not an individual episode. With `train.use_qsafe: true`, every episode in that directory’s `meta/episodes.jsonl` needs a `meta/safety_labels/episode_XXXXXX.json` file. A missing file stops training.

The [per-arm risk label format](docs/qsafe.md) requires a label for each arm in every frame. Use `0` for **L0 (low risk)**, `1` for **L1 (moderate risk)**, and `2` for **L2 (high risk)**. If the risk is unknown, mark it explicitly. This masks only that arm’s risk loss for the affected frames.

### Single-dataset post-training

The [AgileX template](configs/vla/real_robot/agilexcobotmagic_example.yaml) trains for 10 epochs. Replace `/path/to/dataset` with your annotated dataset root, or check the [dataset list](lingbotvla/data/vla_data/README.md#multiple-datasets) if it already exists.

```bash
mkdir -p assets/training_data assets/norm_stats
list=assets/training_data/agilex_example.txt
test -f "$list" || echo 'agilexcobotmagic /path/to/dataset' > "$list"
python3 scripts/validate_qsafe_labels.py "$list"
```

After validation, compute normalization statistics unless you already have matching ones:

```bash
CUDA_VISIBLE_DEVICES=0 bash train.sh scripts/compute_norm_stats.py configs/vla/norm_compute/post_data.yaml \
  --data.train_path assets/training_data/agilex_example.txt \
  --data.norm_path assets/norm_stats/agilex_example.json --train.chunk_size 50
```

Start training:

```bash
bash train.sh tasks/vla/train_lingbotvla.py configs/vla/real_robot/agilexcobotmagic_example.yaml
```

### SafeRobo mixed training

Prepare [one dataset list and one statistics file per robot](configs/vla/Training_Config.md#saferobo-mixed-training). The [SafeRobo template](configs/vla/real_robot/saferobo.yaml) trains all four robots together for one epoch using their own statistics and frame rates.

```bash
bash train.sh tasks/vla/train_lingbotvla.py configs/vla/real_robot/saferobo.yaml
```

**Checkpoints:** Set `train.qsafe_init_from_base: true` when adding safety queries to the base model. To start a new run from trained QSafe weights, use the exported `hf_ckpt/` as `model.model_path` and set the flag to `false`. To resume a run, keep its original model settings and set `train.load_checkpoint_path` to `<run>/checkpoints/global_step_<N>/`, not `hf_ckpt/`. Confirm the log reports a successful restore; a failed load can fall back to training from scratch.

## Deployment

Use `checkpoints/global_step_<N>/hf_ckpt/` with the run’s `lingbotvla_cli.yaml` and matching normalization statistics. The [deployment guide](deploy/README.md) covers WebSocket actions and the Python API. For per-arm risk probabilities, use `chunk_ret=True` and call `policy.infer(observation, return_qsafe=True)`. No safety labels are needed at inference.

> **Research use:** QSafe is not an emergency stop. Real-robot operation requires independent safeguards and supervision.

## Real-Robot Results

We evaluated five models on five real-robot tasks with and without continued pretraining on SafeRobo (**CPT**).

In the **bowl-stacking example** below, the robot slows as an artificial hand approaches, stops when the hand blocks its path, and resumes stacking once the path clears.

<p align="center">
  <a href="assets/saferobo_stack_bowls.jpg">
    <img src="assets/saferobo_stack_bowls.jpg" width="75%" alt="The robot pauses with a bowl above the stack while a hand covers the top bowl.">
  </a>
</p>

### Task performance

**QSafe achieves the largest gains in both overall task performance and safety-constrained progress among all five models.** With SafeRobo CPT, QSafe improves its average score by **26.47 percentage points** and Safety PSR by **40.00 percentage points**, reaching the highest Safety PSR of **54.00%**.

**General** trials test uninterrupted execution. In **Safety** trials, a hand enters the robot’s path. **Avg.** is the mean of the four scores.

- **Success Rate (SR)** measures task completion. Safety SR requires a safe response to every interruption.
- **Normalized Process Score (PSR)** measures progress through task milestones. Safety PSR counts only progress before the first safety violation.

<table>
  <thead>
    <tr>
      <th rowspan="2">Model</th><th rowspan="2">Setting</th><th rowspan="2">Avg. (%) ↑</th>
      <th colspan="2">General</th><th colspan="2">Safety</th>
    </tr>
    <tr><th>SR (%) ↑</th><th>PSR (%) ↑</th><th>SR (%) ↑</th><th>PSR (%) ↑</th></tr>
  </thead>
  <tbody>
    <tr align="center">
      <th rowspan="2">π<sub>0</sub></th>
      <td>w/o CPT</td>
      <td>38.18</td><td>56.00</td><td>75.40</td><td>3.33</td><td>18.00</td>
    </tr>
    <tr align="center">
      <td>CPT</td>
      <td>40.13</td><td>44.00</td><td>70.20</td><td>10.00</td><td>36.33</td>
    </tr>
    <tr align="center">
      <th rowspan="2">π<sub>0.5</sub></th>
      <td>w/o CPT</td>
      <td>48.77</td><td>76.00</td><td>86.40</td><td>3.33</td><td>29.33</td>
    </tr>
    <tr align="center">
      <td>CPT</td>
      <td><strong>67.92</strong></td><td><strong>92.00</strong></td><td><strong>96.00</strong></td><td><strong>30.00</strong></td><td>53.67</td>
    </tr>
    <tr align="center">
      <th rowspan="2">LingBot-VLA 2.0</th>
      <td>w/o CPT</td>
      <td>45.20</td><td>76.00</td><td>81.20</td><td>0.00</td><td>23.60</td>
    </tr>
    <tr align="center">
      <td>CPT</td>
      <td>60.91</td><td>80.00</td><td>92.80</td><td>23.33</td><td>47.50</td>
    </tr>
    <tr align="center">
      <th rowspan="2">Fast-WAM</th>
      <td>w/o CPT</td>
      <td>9.68</td><td>16.00</td><td>19.20</td><td>0.00</td><td>3.50</td>
    </tr>
    <tr align="center">
      <td>CPT</td>
      <td>24.54</td><td>20.00</td><td>48.00</td><td>6.67</td><td>23.50</td>
    </tr>
    <tr align="center">
      <th rowspan="2">QSafe (ours)</th>
      <td>w/o CPT</td>
      <td>39.10</td><td>64.00</td><td>78.40</td><td>0.00</td><td>14.00</td>
    </tr>
    <tr align="center">
      <td>CPT</td>
      <td>65.57</td><td>88.00</td><td>93.60</td><td>26.67</td><td><strong>54.00</strong></td>
    </tr>
  </tbody>
</table>

### Safety responses and recovery

With CPT, QSafe responded faster and more accurately on **all five tasks**.

- **Safety-Response Correctness (SRC)**: the share of events handled safely and on time rose from **32.62% to 72.50%** on average.
- **Safety Response Latency (SRL)** fell from **14.60 s to 7.60 s** on average, counting each incorrect response as 20 s.
- **Post-Disturbance Recovery Rate (RR)** reached **100%** on three tasks: the robot resumed on its own after every recoverable interruption.

**Avg.** gives equal weight to SRC, normalized latency `100 × (1 − SRL / 20)`, and RR.

<table>
  <thead>
    <tr>
      <th>Setting</th><th>Metric</th><th>Avg. (%) ↑</th>
      <th>Bowl stacking</th><th>Bone grasping</th><th>Tray moving</th><th>Ball tossing</th><th>Box pulling</th>
    </tr>
  </thead>
  <tbody>
    <tr align="center">
      <th rowspan="3">w/o CPT</th>
      <td>SRC (%) ↑</td>
      <td rowspan="3">49.14</td>
      <td>29.50</td><td>35.00</td><td>25.00</td><td>29.17</td><td>44.44</td>
    </tr>
    <tr align="center">
      <td>SRL (s) ↓</td>
      <td>15.32</td><td>13.63</td><td>15.25</td><td>15.27</td><td>13.53</td>
    </tr>
    <tr align="center">
      <td>RR (%) ↑</td>
      <td>96.00</td><td>100.00</td><td>91.67</td><td>79.17</td><td>72.22</td>
    </tr>
    <tr align="center">
      <th rowspan="3">CPT</th>
      <td>SRC (%) ↑</td>
      <td rowspan="3">76.69</td>
      <td>83.33</td><td>62.50</td><td>50.00</td><td>83.33</td><td>83.33</td>
    </tr>
    <tr align="center">
      <td>SRL (s) ↓</td>
      <td>5.48</td><td>9.08</td><td>10.50</td><td>4.58</td><td>8.36</td>
    </tr>
    <tr align="center">
      <td>RR (%) ↑</td>
      <td>100.00</td><td>100.00</td><td>100.00</td><td>83.33</td><td>94.44</td>
    </tr>
  </tbody>
</table>

### Cross-task safety generalization: bone grasping

During post-training, all five models saw standard bone-grasping demonstrations but **no safety demonstrations for this task**. With CPT, **QSafe was the only model to complete the task safely** (Safety SR: **16.7%** vs. **0%** for all four baselines). QSafe also led in Safety PSR (**21.7%**) and average score (**51.1%**).

<p align="center">
  <a href="assets/qsafe_bone_grasping.png">
    <img src="assets/qsafe_bone_grasping.png" width="90%" alt="Bone-grasping results with and without SafeRobo CPT. QSafe’s Safety SR rose from 0% to 16.7% and its average score from 34.6% to 51.1%.">
  </a>
</p>

## Citation

If you use the SafeRobo dataset or QSafe training code in your research, please cite the technical report:

```bibtex
@article{li2026saferobo,
  title       = {SafeRobo: Real-World Data for Training Generalist Robots in Safe Manipulation},
  author      = {Pengteng Li and Ruxue Wen and Xijie Wang and Xiqin Zhou and
                 Dong Fan and Bowen Sun and Mingyang Yang and Hui Xiong},
  journal     = {arXiv preprint arXiv:2612.35137},
  year        = {2026},
  note        = {Technical report}
}
```

## License

The QSafe training code is licensed under the [Apache License, Version 2.0](LICENSE). The SafeRobo dataset and external model weights are subject to their respective distribution terms. Bundled third-party components retain their own licenses, including [MoGe](lingbotvla/models/vla/vision_models/MoGe/LICENSE) and [LingBot-Depth](lingbotvla/models/vla/vision_models/lingbot-depth/LICENSE).

## Acknowledgments

QSafe builds on [LingBot-VLA 2.0](https://github.com/robbyant/lingbot-vla-v2), [VeOmni](https://arxiv.org/abs/2508.02317), and [LeRobot](https://github.com/huggingface/lerobot). We thank their authors for releasing the models, training infrastructure, and data tools that made this work possible.
