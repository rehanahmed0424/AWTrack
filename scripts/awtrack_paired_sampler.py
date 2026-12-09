#!/usr/bin/env python3
"""
awtrack_paired_sampler.py — Paired batch sampler for DSL training (Bug #3 fix).

DSL requires each training step to contain a clean frame AND its adverse-condition
variants from the SAME underlying scene. This module provides:

  PairedMOTDatasetWrapper  — wraps MosaicDetection, exposes .samples list of
                             (index, scene_id, condition) tuples derived from
                             annotation image paths.

  PairedConditionSampler   — torch Sampler that groups samples by scene_id and
                             emits one complete 6-tuple per scene per step
                             (clean + 5 conditions in a fixed order), so a batch
                             of N = scenes_per_step × 6 images always contains
                             the required pairs.

Expected file_name convention in annotations_all.json (after Cell 5d patching):
    "clean_MOT17-02-FRCNN/img1/000001.jpg"
    "rain_MOT17-02-FRCNN/img1/000001.jpg"
    "fog_MOT17-02-FRCNN/img1/000001.jpg"
    "snow_MOT17-02-FRCNN/img1/000001.jpg"
    "haze_MOT17-02-FRCNN/img1/000001.jpg"
    "night_MOT17-02-FRCNN/img1/000001.jpg"

Scene key = everything after the first "_": "MOT17-02-FRCNN/img1/000001.jpg"
Condition = the leading prefix: "clean", "rain", etc.

Place this file at /kaggle/working/scripts/awtrack_paired_sampler.py
(Cell 5 copies /scripts → /ByteTrack via sys.path; this file is imported
in yolox_x_awtrack.py get_data_loader() and in awtrack_trainer.py).
"""

from __future__ import annotations

import random
import zlib
from collections import defaultdict
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

# ── Condition ordering ────────────────────────────────────────────────────────
# Must match the order assumed by MultiConditionDSLLoss.
CONDITIONS = ["clean", "rain", "fog", "snow", "haze", "night"]
CONDITION_TO_IDX = {c: i for i, c in enumerate(CONDITIONS)}
NUM_CONDITIONS = len(CONDITIONS)   # 6


# ── Dataset wrapper ────────────────────────────────────────────────────────────

class PairedMOTDatasetWrapper(Dataset):
    """
    Thin wrapper around MosaicDetection that exposes .samples:
        [(dataset_index, scene_key, condition), ...]

    scene_key is the part of the file_name *after* the condition prefix+underscore,
    e.g. "MOT17-02-FRCNN/img1/000001.jpg".  Two entries with the same scene_key
    but different conditions correspond to the same physical frame.
    """

    def __init__(self, dataset):
        """
        Args:
            dataset: MosaicDetection (or any Dataset whose underlying .dataset
                     has a .annotations list of dicts with 'file_name' keys, or
                     a .imgs / .data_infos list with 'file_name').
        """
        self._dataset = dataset
        self.samples: List[Tuple[int, str, str]] = self._build_samples()

        # ── Scene-synchronized augmentation (required for DSL alignment) ────────
        # TrainTransform._mirror() does an UNCONDITIONAL `if random.randrange(2):
        # flip` on every call — independently for every image. Even with Mosaic
        # removed, that means the "clean" and "rain" variants of the SAME scene
        # could be flipped differently from each other, breaking the pixel/box
        # alignment DSL depends on (a flipped clean frame vs. an unflipped rain
        # frame are not spatially comparable). TrainTransform never calls
        # random_perspective() itself (only MosaicDetection does), so flip is the
        # only geometric op left once Mosaic is out — meaning this single fix
        # actually closes the alignment gap completely, not just partially.
        #
        # Fix: seed Python's + NumPy's RNG deterministically from the scene_key
        # (not the condition or dataset index) immediately before delegating to
        # the underlying dataset, and restore the previous RNG state after. This
        # makes all 6 condition-variants of one scene draw the SAME flip decision
        # and the SAME HSV jitter gains, while different scenes still get
        # independent, varied augmentation across the dataset as a whole.
        self._idx_to_scene: Dict[int, str] = {
            idx: scene_key for idx, scene_key, _condition in self.samples
        }

    @staticmethod
    def _scene_seed(scene_key: str) -> int:
        # Deterministic, stable across processes/workers (unlike Python's
        # built-in hash(), which is salted per-process unless PYTHONHASHSEED
        # is fixed) — crc32 gives a stable 32-bit int from the string bytes.
        return zlib.crc32(scene_key.encode("utf-8"))

    def _build_samples(self) -> List[Tuple[int, str, str]]:
        """Extract (index, scene_key, condition) from the wrapped dataset."""
        samples = []
        ann_list = self._get_annotation_list()

        for idx, info in enumerate(ann_list):
            fname = info.get("file_name", "") or info.get("filename", "")
            fname = fname.replace("\\", "/")
            # fname looks like "rain_MOT17-02-FRCNN/img1/000001.jpg"
            if "_" not in fname:
                # Unrecognised format — skip rather than crash
                continue
            prefix, rest = fname.split("_", 1)
            if prefix not in CONDITION_TO_IDX:
                # e.g. a val-only image that slipped in; skip
                continue
            samples.append((idx, rest, prefix))

        return samples

    def _get_annotation_list(self):
        """
        Navigate the wrapper chain to find the list of annotation dicts with
        'file_name' keys.

        ByteTrack's MOTDataset does NOT store a flat annotation list — it wraps
        pycocotools.COCO. The image list (which has the 'file_name' fields we need
        for condition/scene parsing) lives at:
            ds.coco.dataset['images']   ← list of dicts, each has 'file_name'

        The image ordering in coco.dataset['images'] matches the order of
        ds.coco.getImgIds(), which is what ByteTrack uses for ds.ids, so
        enumerate(ann_list) correctly maps index → image info.

        Fallback chain for other YOLOX/COCO-based dataset variants:
          1. ds.coco.dataset['images']  — ByteTrack MOTDataset (primary target)
          2. ds.annotations             — some YOLOX forks
          3. ds.imgs                    — pycocotools COCO object if exposed directly
          4. ds.data_infos              — mmdetection-style datasets
          5. ds._annotations            — private attr fallback
        """
        ds = self._dataset
        # Unwrap any MosaicDetection / wrapper layers
        while hasattr(ds, "_dataset"):
            ds = ds._dataset

        # ── Primary: ByteTrack MOTDataset uses pycocotools COCO internally ────
        if hasattr(ds, 'coco') and hasattr(ds.coco, 'dataset'):
            imgs = ds.coco.dataset.get('images', [])
            if imgs and isinstance(imgs[0], dict) and 'file_name' in imgs[0]:
                return imgs

        # ── Fallbacks for other YOLOX/COCO dataset variants ──────────────────
        for attr in ("annotations", "data_infos", "_annotations"):
            if hasattr(ds, attr):
                lst = getattr(ds, attr)
                if lst and isinstance(lst[0], dict):
                    return lst

        # imgs attribute: could be a COCO .imgs dict (id→info), not a list
        if hasattr(ds, 'imgs'):
            candidate = getattr(ds, 'imgs')
            if isinstance(candidate, dict):
                # pycocotools stores {img_id: img_info_dict} — convert to list
                lst = list(candidate.values())
            else:
                lst = candidate
            if lst and isinstance(lst[0], dict):
                return lst

        raise AttributeError(
            "PairedMOTDatasetWrapper: could not find annotation list on the inner "
            f"dataset ({type(ds).__name__}).\n"
            "ByteTrack's MOTDataset should expose ds.coco.dataset['images'] — "
            "check that the dataset loaded correctly (COCO JSON parsed without error).\n"
            f"Available attrs on {type(ds).__name__}: "
            f"{[a for a in dir(ds) if not a.startswith('__')]}"
        )

    def __len__(self):
        return len(self._dataset)

    def __getitem__(self, idx):
        scene_key = self._idx_to_scene.get(idx)
        if scene_key is None:
            # Shouldn't happen for indices that came from PairedConditionSampler
            # (they're all sourced from self.samples), but fall back to the
            # unsynchronized path rather than crashing if this wrapper is ever
            # used outside that sampler (e.g. quick manual testing).
            return self._dataset[idx]

        seed = self._scene_seed(scene_key)
        py_state = random.getstate()
        np_state = np.random.get_state()
        try:
            random.seed(seed)
            np.random.seed(seed & 0xFFFFFFFF)
            return self._dataset[idx]
        finally:
            # Restore the global RNG state so this doesn't make augmentation
            # deterministic/repetitive ACROSS different scenes — only WITHIN
            # the 6 condition-variants of the same scene should be synchronized.
            random.setstate(py_state)
            np.random.set_state(np_state)


# ── Sampler ────────────────────────────────────────────────────────────────────

class PairedConditionSampler(Sampler):
    """
    Emits batches where every group of 6 consecutive indices corresponds to
    (clean, rain, fog, snow, haze, night) versions of the *same* scene.

    Constructor args:
        samples          — list of (index, scene_key, condition) from
                           PairedMOTDatasetWrapper.samples
        scenes_per_step  — how many distinct scenes per batch  (= batch_size // 6)
        drop_incomplete  — if True (default), skip scenes missing any condition
        seed             — RNG seed for reproducible shuffling

    The sampler yields indices in groups of 6 × scenes_per_step each epoch,
    so DataLoader(drop_last=True) discards any partial last batch cleanly.
    """

    def __init__(
        self,
        samples: List[Tuple[int, str, str]],
        scenes_per_step: int = 4,
        drop_incomplete: bool = True,
        seed: int = 0,
    ):
        self.scenes_per_step = scenes_per_step
        self.drop_incomplete = drop_incomplete
        self.seed = seed
        self._epoch = 0

        # Build scene → {condition: dataset_index} map
        scene_map: Dict[str, Dict[str, int]] = defaultdict(dict)
        for idx, scene_key, condition in samples:
            scene_map[scene_key][condition] = idx

        # Keep only fully-paired scenes (all 6 conditions present)
        self._complete_scenes: List[Dict[str, int]] = []
        self._incomplete_scenes: List[Dict[str, int]] = []

        for scene_key, cond_map in scene_map.items():
            if all(c in cond_map for c in CONDITIONS):
                self._complete_scenes.append(cond_map)
            else:
                self._incomplete_scenes.append(cond_map)

        if self._incomplete_scenes and not drop_incomplete:
            # Pad missing conditions by repeating clean if available
            for cond_map in self._incomplete_scenes:
                fallback = cond_map.get("clean", next(iter(cond_map.values())))
                for c in CONDITIONS:
                    cond_map.setdefault(c, fallback)
                self._complete_scenes.append(cond_map)

        n_complete = len(self._complete_scenes)
        n_dropped  = len(self._incomplete_scenes) if drop_incomplete else 0
        print(
            f"[PairedConditionSampler] {n_complete} fully-paired scenes "
            f"({n_dropped} incomplete dropped) | "
            f"{scenes_per_step} scenes/step → batch_size = {scenes_per_step * NUM_CONDITIONS}"
        )
        if n_complete == 0:
            raise RuntimeError(
                "PairedConditionSampler: no fully-paired scenes found!\n"
                "Check that annotations_all.json file_name fields follow the pattern:\n"
                "  '<condition>_<seq>/img1/<frame>.jpg'\n"
                "and that all 6 conditions exist: " + str(CONDITIONS)
            )

    def set_epoch(self, epoch: int):
        """Call before each epoch (ByteTrack Trainer calls this via sampler.set_epoch)."""
        self._epoch = epoch

    def __len__(self):
        # Total indices emitted = complete_scenes × 6, rounded down to batch boundary
        n_steps = len(self._complete_scenes) // self.scenes_per_step
        return n_steps * self.scenes_per_step * NUM_CONDITIONS

    def __iter__(self) -> Iterator[int]:
        rng = random.Random(self.seed + self._epoch)
        scenes = list(self._complete_scenes)
        rng.shuffle(scenes)

        # Truncate to an exact multiple of scenes_per_step
        n_steps = len(scenes) // self.scenes_per_step
        scenes = scenes[: n_steps * self.scenes_per_step]

        for step_start in range(0, len(scenes), self.scenes_per_step):
            step_scenes = scenes[step_start : step_start + self.scenes_per_step]
            for cond_map in step_scenes:
                for condition in CONDITIONS:       # fixed order: clean first
                    yield cond_map[condition]
