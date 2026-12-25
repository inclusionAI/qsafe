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

"""Strict lazy per-episode risk labels; inclusive input intervals, null is unknown."""

import bisect
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import List, Mapping, Sequence

from lingbotvla.utils.qsafe_contract import RISK_CLASSES


class SafetyLabelError(ValueError):
    """Semantic errors must never be hidden by random dataset retries."""


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path):
    try:
        with Path(path).open() as f:
            return [json.loads(line) for line in f if line.strip()]
    except (OSError, ValueError) as exc:
        raise SafetyLabelError(f"Cannot read labels/metadata {path}: {exc}") from exc


class EpisodeIntervals:
    """Normalized intervals for exactly one episode, discarded after lookup."""

    def __init__(self, record):
        self.record = record
        self.ends = {arm: [segment[1] for segment in record[arm]] for arm in ("left", "right")}

    def lookup(self, episode, frame):
        if episode != self.record["episode_index"] or type(frame) is not int or not 0 <= frame < self.record["length"]:
            raise SafetyLabelError(f"Unknown/out-of-bounds anchor: {episode}/{frame}")
        labels = [self.record[arm][bisect.bisect_right(self.ends[arm], frame)][2] for arm in ("left", "right")]
        return labels, [label >= 0 for label in labels]

    def counts(self):
        result = {}
        for arm in ("left", "right"):
            counts = Counter()
            for start, end, label in self.record[arm]:
                counts[str(label)] += end - start
            result[arm] = dict(counts)
        return result


DEFAULT_EPISODE_LABEL_MAX_BYTES = 1024 * 1024


def episode_metadata_ends(episodes: Sequence[Mapping]) -> List[int]:
    """Compute compact frame offsets without requiring dense source IDs."""
    ends = []
    total = 0
    previous = -1
    for position, episode in enumerate(episodes):
        if not isinstance(episode, Mapping):
            raise SafetyLabelError(f"Invalid episode metadata at position {position}")
        ep, length = episode.get("episode_index"), episode.get("length")
        if type(ep) is not int or ep <= previous:
            raise SafetyLabelError(f"Expected a nonnegative, strictly increasing episode ID at position {position}")
        if type(length) is not int or length <= 0:
            raise SafetyLabelError(f"Expected a positive integer length for episode {ep}")
        previous = ep
        total += length
        ends.append(total)
    if not ends:
        raise SafetyLabelError("Empty episode metadata")
    return ends


def normalize_episode_record(record, episode: int, length: int, fps: float) -> dict:
    """Validate metadata and an explicit risk partition for each arm."""
    if not isinstance(record, dict):
        raise SafetyLabelError("Episode annotation must be a JSON object")
    if (
        type(record.get("episode_index")) is not int
        or record["episode_index"] != episode
        or type(record.get("length")) is not int
        or record["length"] != length
        or type(record.get("fps")) not in (int, float)
        or record["fps"] != fps
    ):
        raise SafetyLabelError(f"Episode/length/fps mismatch: expected {episode}/{length}/{fps}")
    if record.get("frame_interval") != "zero_based_inclusive":
        raise SafetyLabelError("QSafe requires frame_interval=zero_based_inclusive")
    normalized = {"episode_index": episode, "length": length}
    for arm in ("left", "right"):
        normalized[arm] = normalize_risk_arm(record.get(arm), length)
    return normalized


def read_episode_json(path: Path, max_bytes: int = DEFAULT_EPISODE_LABEL_MAX_BYTES) -> dict:
    """Read at most max_bytes + 1 bytes, including when a file grows during reading."""
    if type(max_bytes) is not int or max_bytes <= 0:
        raise SafetyLabelError("qsafe_label_max_bytes must be a positive integer")
    try:
        with Path(path).open("rb") as stream:
            payload = stream.read(max_bytes + 1)
        if len(payload) > max_bytes:
            raise SafetyLabelError(f"Label exceeds qsafe_label_max_bytes={max_bytes}: {path}")
        record = json.loads(payload)
        if not isinstance(record, dict):
            raise SafetyLabelError("Episode annotation must be a JSON object")
        return record
    except (OSError, ValueError, RecursionError) as exc:
        raise SafetyLabelError(f"Cannot read episode labels {path}: {exc}") from exc


class EpisodeSafetyLabels:
    """Check file coverage at construction, but read JSON only on demand.

    Only episode IDs and frame offsets are retained. Each lookup opens, validates and
    normalizes one episode, then releases it. This bounds input bytes, not total
    Python/RSS memory. Missing/malformed annotations always raise an error.
    """

    def __init__(
        self,
        root,
        episodes: Sequence[Mapping],
        fps: float,
        max_bytes: int = DEFAULT_EPISODE_LABEL_MAX_BYTES,
    ):
        if type(fps) not in (int, float) or not 0 < fps < float("inf"):
            raise SafetyLabelError(f"Invalid metadata fps: {fps}")
        if type(max_bytes) is not int or max_bytes <= 0:
            raise SafetyLabelError("qsafe_label_max_bytes must be a positive integer")
        self.label_dir = Path(root) / "meta/safety_labels"
        self.episode_ends = episode_metadata_ends(episodes)
        self.episode_ids = [episode["episode_index"] for episode in episodes]
        # One directory listing avoids a separate stat per episode on shared storage.
        try:
            with os.scandir(self.label_dir) as entries:
                files = {entry.name for entry in entries if entry.is_file()}
        except OSError as exc:
            raise SafetyLabelError(f"QSafe requires risk labels in {self.label_dir}: {exc}") from exc
        for episode in self.episode_ids:
            path = self._episode_path(episode)
            if path.name not in files:
                raise SafetyLabelError(f"Missing required Qsafe label file: {path}")
        self.fps = fps
        self.max_bytes = max_bytes

    @classmethod
    def from_dataset(cls, root: Path, info: Mapping, max_bytes: int = DEFAULT_EPISODE_LABEL_MAX_BYTES):
        """Use the same metadata and label coverage checks in training and validation."""
        episodes = read_jsonl(root / "meta/episodes.jsonl")
        labels = cls(root, episodes, info.get("fps"), max_bytes)
        for key, actual in (("total_episodes", len(episodes)), ("total_frames", labels.episode_ends[-1])):
            if type(info.get(key)) is not int or info[key] != actual:
                raise SafetyLabelError(f"{root}: {key} does not match info.json (expected {actual})")
        return labels

    def _episode_path(self, episode: int) -> Path:
        return self.label_dir / f"episode_{episode:06d}.json"

    def episode_length(self, episode: int) -> int:
        if type(episode) is not int:
            raise SafetyLabelError(f"Unknown episode: {episode}")
        position = bisect.bisect_left(self.episode_ids, episode)
        if position == len(self.episode_ids) or self.episode_ids[position] != episode:
            raise SafetyLabelError(f"Unknown episode: {episode}")
        start = self.episode_ends[position - 1] if position else 0
        return self.episode_ends[position] - start

    def load_episode(self, episode: int) -> EpisodeIntervals:
        """Validate one file. Returned normalized labels are never retained here."""
        length = self.episode_length(episode)
        path = self._episode_path(episode)
        try:
            record = read_episode_json(path, self.max_bytes)
            normalized = normalize_episode_record(record, episode, length, self.fps)
            return EpisodeIntervals(normalized)
        except (ValueError, TypeError, KeyError, RecursionError) as exc:
            raise SafetyLabelError(f"Invalid episode labels {path}: {exc}") from exc

    def lookup(self, episode: int, frame: int):
        length = self.episode_length(episode)
        if type(frame) is not int or not 0 <= frame < length:
            raise SafetyLabelError(f"Out-of-bounds anchor: {episode}/{frame}")
        return self.load_episode(episode).lookup(episode, frame)


def normalize_risk_arm(arm, length):
    """Validate a complete risk partition. Unknown is -1, never implicit low risk.

    All intervals must be ordered, non-overlapping and cover [0, length-1].
    Missing annotations are errors; explicit unresolved intervals are valid input.
    """
    if not isinstance(arm, dict) or not isinstance(arm.get("safety_periods"), list):
        raise SafetyLabelError("Missing risk arm/safety_periods")
    periods = arm["safety_periods"]
    if type(arm.get("n_periods")) is not int or arm["n_periods"] != len(periods):
        raise SafetyLabelError("Invalid/mismatched risk n_periods")
    cursor, segments = 0, []
    for period in periods:
        if not isinstance(period, dict):
            raise SafetyLabelError("Risk safety_periods must contain objects")
        start, end = period.get("start_frame"), period.get("end_frame")
        if type(start) is not int or type(end) is not int or start != cursor or not start <= end < length:
            raise SafetyLabelError(
                f"Risk intervals must be an ordered full partition: {start}:{end}, expected {cursor}"
            )
        if not {"risk_id", "risk_valid", "type"} <= period.keys():
            raise SafetyLabelError("Risk interval requires explicit risk_id, risk_valid and type")
        risk_id, valid, kind = period["risk_id"], period["risk_valid"], period["type"]
        if type(valid) is not bool:
            raise SafetyLabelError("risk_valid must be boolean")
        if valid:
            if type(risk_id) is not int or not 0 <= risk_id < 3 or kind != RISK_CLASSES[risk_id]:
                raise SafetyLabelError("Valid risk_id/type must match 0=low_risk, 1=moderate_risk, 2=high_risk")
            label = risk_id
        else:
            if risk_id is not None or kind is not None:
                raise SafetyLabelError("Unresolved risk intervals require risk_id=null and type=null")
            label = -1
        if segments and segments[-1][2] == label:
            segments[-1][1] = end + 1
        else:
            segments.append([start, end + 1, label])
        cursor = end + 1
    if cursor != length:
        raise SafetyLabelError("Risk intervals must cover the entire arm timeline; write explicit unknown intervals")
    return segments
