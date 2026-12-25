# Copyright 2026 Robbyant Team and/or its affiliates
# Modifications Copyright 2026 Ant Group Co., Ltd.
#
# Modified for QSafe: read SafeRobo metadata and per-arm risk labels.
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


import inspect
import json
import os
from bisect import bisect_right
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.utils.data import Dataset
from torchvision.transforms.v2 import Resize

try:
    from lerobot.datasets.lerobot_dataset import CODEBASE_VERSION, LeRobotDatasetMetadata
    from lerobot.datasets.lerobot_dataset import LeRobotDataset as BaseLeRobotDataset
except ImportError:
    from lerobot.common.datasets.lerobot_dataset import CODEBASE_VERSION, LeRobotDatasetMetadata
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset as BaseLeRobotDataset

from ...utils import logging
from .safety_labels import (
    DEFAULT_EPISODE_LABEL_MAX_BYTES,
    EpisodeSafetyLabels,
    SafetyLabelError,
    read_jsonl,
)
from .utils import FeatureTransform
from .video_utils import decode_video_frames, get_video_info


logger = logging.get_logger(__name__)
# The lerobot.datasets namespace is shared by the v2.1 and v3 readers.
LEROBOT_DATASET_API = CODEBASE_VERSION.split(".")[0]


def _to_relative_indices(dataset, query_indices):
    index_map = getattr(dataset, "_absolute_to_relative_idx", None)
    if index_map is None:
        return query_indices
    return [index_map[idx] for idx in query_indices]


def _get_task_name(tasks, task_idx):
    if hasattr(tasks, "iloc"):
        return tasks.iloc[task_idx].name
    return tasks[task_idx]


def _resolve_lerobot_location(repo_id):
    repo_path = Path(repo_id).expanduser()
    if repo_path.exists():
        return repo_path.name, repo_path
    return repo_id, None


@contextmanager
def _load_metadata(repo_id, root):
    """Recover missing video dimensions in local LeRobot v2 exports without editing them."""
    try:
        metadata = LeRobotDatasetMetadata(repo_id=repo_id, root=root)
    except TypeError:
        # LeRobot v2 converts every shape to a tuple, including null video shapes.
        if root is None or LEROBOT_DATASET_API != "v2":
            raise
        info = json.loads((root / "meta/info.json").read_text())
        missing = [key for key, ft in info["features"].items() if ft["dtype"] == "video" and ft["shape"] is None]
        if not missing:
            raise
    else:
        yield metadata
        return

    episodes = read_jsonl(root / "meta/episodes.jsonl")
    if not episodes:
        raise SafetyLabelError(f"Empty episode metadata: {root}")
    first_id = episodes[0]["episode_index"]
    for key in missing:
        path = root / info["video_path"].format(
            episode_chunk=first_id // info["chunks_size"], episode_index=first_id, video_key=key
        )
        video = get_video_info(path)
        info["features"][key]["shape"] = [video["video.height"], video["video.width"], video["video.channels"]]

    # Public LeRobot reopens metadata in the dataset constructor. Keep the
    # corrected view alive for both reads without modifying the source files.
    with TemporaryDirectory() as tmp:
        for name in ("data", "videos"):
            (Path(tmp) / name).symlink_to((root / name).absolute(), target_is_directory=True)
        meta = Path(tmp) / "meta"
        meta.mkdir()
        for path in (root / "meta").iterdir():
            if path.name != "info.json":
                (meta / path.name).symlink_to(path.absolute())
        (meta / "info.json").write_text(json.dumps(info))
        yield LeRobotDatasetMetadata(repo_id=repo_id, root=Path(tmp))


class LeRobotDataset(BaseLeRobotDataset):
    def __init__(
        self,
        repo_id: str,
        load_image: bool = True,
        source_root: Path | None = None,
        **kwargs,
    ):
        self._source_root = source_root
        super().__init__(repo_id, **kwargs)
        self.load_image = load_image
        self._episode_positions = None
        if LEROBOT_DATASET_API == "v2" and self.episodes is not None:
            self._episode_positions = {ep: pos for pos, ep in enumerate(self.episodes)}

    def load_hf_dataset(self, *args, **kwargs):
        # A temporary metadata path would create a new Parquet cache on every rank.
        if self._source_root is not None:
            self.root = self.meta.root = self._source_root
        return super().load_hf_dataset(*args, **kwargs)

    def _query_hf_dataset(self, query_indices: dict[str, list[int]]) -> dict:
        """
        Query dataset for indices across keys, skipping video keys.

        Tries column-first [key][indices] for speed, falls back to row-first.

        Args:
            query_indices: Dict mapping keys to index lists to retrieve

        Returns:
            Dict with stacked tensors of queried data (video keys excluded)
        """
        result: dict = {}
        for key, q_idx in query_indices.items():
            if key in self.meta.video_keys:
                continue
            # Map absolute indices to relative indices if needed
            relative_indices = _to_relative_indices(self, q_idx)
            result[key] = torch.stack(self.hf_dataset[relative_indices][key])
        return result

    def _query_videos(self, query_timestamps: dict[str, list[float]], ep_idx: int) -> dict[str, torch.Tensor]:
        """Note: When using data workers (e.g. DataLoader with num_workers>0), do not call this function
        in the main process (e.g. by using a second Dataloader with num_workers=0). It will result in a
        Segmentation Fault. This probably happens because a memory reference to the video loader is created in
        the main process and a subprocess fails to access it.
        """
        item = {}
        for vid_key, query_ts in query_timestamps.items():
            if LEROBOT_DATASET_API == "v3":
                # LeRobot v3 stores episodes sequentially in a shared mp4, so
                # query timestamps are relative to the episode start.
                ep = self.meta.episodes[ep_idx]
                from_timestamp = ep[f"videos/{vid_key}/from_timestamp"]
                query_ts = [from_timestamp + ts for ts in query_ts]

            video_path = self.root / self.meta.get_video_file_path(ep_idx, vid_key)
            frames = decode_video_frames(video_path, query_ts, self.tolerance_s, self.video_backend)
            item[vid_key] = frames.squeeze(0)

        return item

    def __getitem__(self, idx) -> dict:
        # Ensure dataset is loaded when we actually need to read from it
        item = self.hf_dataset[idx]
        ep_idx = item["episode_index"].item()
        
        query_indices = None
        if self.delta_indices is not None:
            # v2 indexes frame bounds by position, but video paths use the original ID.
            position = ep_idx
            if self._episode_positions is not None:
                try:
                    position = self._episode_positions[ep_idx]
                except KeyError as exc:
                    raise SafetyLabelError(f"Unknown episode {ep_idx} at row {idx} in {self.root}") from exc
            query_indices, padding = self._get_query_indices(idx, position)
            query_result = self._query_hf_dataset(query_indices)
            item = {**item, **padding}
            for key, val in query_result.items():
                item[key] = val
            
        if len(self.meta.video_keys) > 0 and self.load_image:
            current_ts = item["timestamp"].item()
            query_timestamps = self._get_query_timestamps(current_ts, query_indices)
            video_frames = self._query_videos(query_timestamps, ep_idx)
            item = {**video_frames, **item}

        if self.image_transforms is not None and self.load_image:
            image_keys = self.meta.camera_keys
            for cam in image_keys:
                item[cam] = self.image_transforms(item[cam])
        # Add task as a string
        task_idx = item["task_index"].item()
        item["task"] = _get_task_name(self.meta.tasks, task_idx)

        return item


class VLADataset(Dataset):
    def __init__(
        self,
        repo_id,
        data_name,
        dataset_config,
        robot_config_root,
        config=None,
        processor=None,
        video_backend = 'torchcodec',
        chunk_size = 50,
        image_size = (224, 224),
        do_nomalize = True,
        return_item = False,
        disabled_image_features = False,
        feature_transform = None,
        transform=None,
        image_augment = False,
        use_depth_align = False,
        use_future_image = False,
    ):
        if do_nomalize and config is None:
            raise ValueError("VLADataset requires a model config; pass model.config via build_vla_dataset.")

        self.processor = processor
        self.config = config
        self.chunk_size = chunk_size
        self.data_name = data_name
        self.disabled_image_features = disabled_image_features
        self.use_depth_align = use_depth_align
        self.use_future_image = use_future_image

        load_image = True if do_nomalize else False

        if feature_transform is None:
            robot_config = os.path.join(robot_config_root, f'{data_name}.yaml')
            self.feature_transform = FeatureTransform(robot_config, dataset_config, self.config, \
                        processor, disabled_image_features, do_nomalize, \
                        chunk_size=chunk_size, return_item_befor_padding=return_item,\
                        image_augment=image_augment, use_depth_align=use_depth_align,
                        use_future_image=use_future_image)
        else:
            self.feature_transform = feature_transform

        self.action_features = self.feature_transform.actions
        self.state_features = self.feature_transform.states
        self.image_features = self.feature_transform.images
        
        lerobot_repo_id, lerobot_root = _resolve_lerobot_location(repo_id)
        with _load_metadata(lerobot_repo_id, lerobot_root) as metadata:
            self.dataset_meta = metadata
            merged_delta = {**self.get_delta_timestamps(), **self.get_video_delta_timestamps()}
            kwargs = {}
            if "dataset_meta" in inspect.signature(BaseLeRobotDataset.__init__).parameters:
                kwargs["dataset_meta"] = metadata
            if LEROBOT_DATASET_API == "v2":
                # Otherwise LeRobot looks for files numbered 0..total_episodes-1.
                episode_ids = list(metadata.episodes)
                if episode_ids != list(range(metadata.total_episodes)):
                    kwargs["episodes"] = episode_ids
            self.dataset = LeRobotDataset(
                repo_id=lerobot_repo_id,
                root=metadata.root,
                source_root=lerobot_root if metadata.root != lerobot_root else None,
                image_transforms=Resize(image_size),
                delta_timestamps=merged_delta,
                load_image=load_image,
                **kwargs,
            )
            self.dataset_meta = self.dataset.meta

        self.safety_labels = None
        if getattr(config, "use_qsafe", False):
            self.safety_labels = EpisodeSafetyLabels.from_dataset(
                self.dataset.root, self.dataset_meta.info,
                max_bytes=getattr(dataset_config, "qsafe_label_max_bytes", DEFAULT_EPISODE_LABEL_MAX_BYTES),
            )
            self._episode_ends = self.safety_labels.episode_ends
            if self._episode_ends[-1] != len(self.dataset):
                raise SafetyLabelError("Dataset length does not match episode label metadata")

        self.return_item = return_item
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def get_features(self):
        features = set()
        for feature_category, _features in self.feature_transform.org_features.items():
            if len(self.feature_transform.actions_convert_from_state)>0 and feature_category == 'actions':
                continue
            features.update(_features)
        features.update(self.feature_transform.feature_to_keep)
        features = [x for x in list(features) if x not in ['action_is_pad', 'task', 'subtask']]
        return features

    def get_delta_timestamps(self, return_indices = False):
        delta_timestamps = {}
        fps = None if return_indices else self.dataset_meta.fps
        if not len(self.feature_transform.actions_convert_from_state)>0:
            for action_feature in self.feature_transform.org_features['actions']:
                delta_timestamps[action_feature] = [t / fps if fps else t for t in range(self.chunk_size)]
        else:
            for state_feature in self.feature_transform.org_features['states']:
                delta_timestamps[state_feature] = [t / fps if fps else t for t in range(self.chunk_size+1)]
        return delta_timestamps

    def get_video_delta_timestamps(self):
        """Multi-frame time offsets for video keys; returns an empty dict when disabled."""

        fps = self.dataset_meta.fps
        if self.use_future_image:
            offsets = [0, (self.chunk_size - 1) / fps]
            return {cam: offsets for cam in self.feature_transform.org_features['images']}
        else:
            return {}

    def check_lerobot_item(self, item):
        # if state or action is a 0-d tensor, convert it to 1-d tensor
        if not len(self.feature_transform.actions_convert_from_state)>0:
            for action_feature in self.feature_transform.org_features['actions']:
                if len(item[action_feature].shape) == 1:
                    item[action_feature] = item[action_feature].unsqueeze(-1)
            
            for state_feature in self.feature_transform.org_features['states']:
                if len(item[state_feature].shape) == 0:
                    item[state_feature] = item[state_feature].unsqueeze(-1)
        else:
            for state_feature in self.feature_transform.org_features['states']:
                if len(item[state_feature].shape) == 1:
                    item[state_feature] = item[state_feature].unsqueeze(-1)
        return item

    def getitem(self, idx):
        expected_anchor = None
        if self.safety_labels is not None:
            if not 0 <= idx < len(self):
                raise IndexError(idx)
            position = bisect_right(self._episode_ends, idx)
            start = self._episode_ends[position - 1] if position else 0
            expected_anchor = (self.safety_labels.episode_ids[position], idx - start)
        raw_item = self.check_lerobot_item(self.dataset[idx])
        phase = None
        if self.safety_labels is not None:
            anchor = (int(raw_item["episode_index"].item()), int(raw_item["frame_index"].item()))
            if expected_anchor != anchor:
                raise SafetyLabelError(f"Anchor mapping mismatch: expected {expected_anchor}, got {anchor}")
            phase = self.safety_labels.lookup(*anchor)
        if (
            self.use_future_image
            and "future_video_effective_fps" not in raw_item
            and hasattr(self, "dataset_meta")
        ):
            raw_item["future_video_effective_fps"] = torch.tensor(
                float(self.dataset_meta.fps) / float(max(1, self.chunk_size - 1)),
                dtype=torch.float32,
            )
        item = self.feature_transform.apply(raw_item)

        if self.transform is not None:
            item = self.transform(item, raw_item, self.feature_transform.feature_config.images, self.feature_transform.key_mapping)
        if phase is not None:
            item["arm_phase_labels"] = torch.tensor(phase[0], dtype=torch.long)
            item["arm_phase_valid_mask"] = torch.tensor(phase[1], dtype=torch.bool)
        return item

    def __getitem__(self, idx):
        item = self.getitem(idx)
        return item
