#!/usr/bin/env python3
# encoding: utf-8
"""
AWTrack training experiment config — v19 (DSL fully wired)
File location: D:\mot_research\ByteTrack\exps\example\mot\yolox_x_awtrack.py

Usage:
    cd D:\mot_research\ByteTrack
    python tools/train.py -f exps/example/mot/yolox_x_awtrack.py -d 1 -b 24 --fp16 -o -c pretrained/yolox_x.pth

    -b 24  = batch_size 24 = 4 scenes × 6 conditions (required for DSL pairing)
             If OOM: use -b 12 (2 scenes × 6 conditions, slower but same math)
    -d 1   = 1 GPU
    --fp16 = half-precision
    -o     = occupy GPU memory
    -c     = pretrained COCO weights
"""

import os
import sys
import torch
import torch.nn as nn

YOLOX_ROOT   = r"D:\mot_research\YOLOX"
SCRIPTS_ROOT = r"D:\mot_research\scripts"
sys.path.insert(0, YOLOX_ROOT)
sys.path.insert(0, SCRIPTS_ROOT)

from yolox.exp import Exp as MyExp


class Exp(MyExp):
    """
    AWTrack training config — extends YOLOX-X ByteTrack base config.
    v19 changes vs v18:
      - batch_size must be multiple of 6 (6 = 1 clean + 5 conditions)
      - get_data_loader() uses PairedConditionSampler for DSL pairing
      - get_trainer() returns AWTrackTrainer (DSL loss actually called)
      - model.backbone.backbone attachment (Bug #1 already fixed by Cell 5b)
    """

    def __init__(self):
        super(Exp, self).__init__()

        # ── Model ─────────────────────────────────────────────────────────
        self.num_classes   = 1
        self.depth         = 1.33
        self.width         = 1.25
        self.exp_name      = "yolox_x_awtrack"

        # ── AWTrack module flags ───────────────────────────────────────────
        self.use_cond_module = True
        self.use_ald         = True
        self.use_dsl         = True

        # ── Data ──────────────────────────────────────────────────────────
        self.data_dir     = r"D:\mot_research\MOT17"
        self.train_ann    = "annotations_all.json"
        self.val_ann      = "val_half.json"
        self.input_size   = (800, 1440)
        self.test_size    = (800, 1440)
        self.random_size  = (18, 32)
        self.max_labels   = 500

        # ── Training schedule ──────────────────────────────────────────────
        self.max_epoch        = 20
        self.warmup_epochs    = 1
        self.no_aug_epochs    = 2
        self.basic_lr_per_img = 0.001 / 64.0
        self.min_lr_ratio     = 0.05
        self.weight_decay     = 5e-4
        self.momentum         = 0.9

        # ── DSL loss weights ───────────────────────────────────────────────
        self.dsl_alpha = 1.0
        self.dsl_beta  = 1.0
        self.dsl_tv    = 0.01

        # ── Augmentation ───────────────────────────────────────────────────
        self.mosaic_prob  = 1.0
        self.mixup_prob   = 1.0
        self.hsv_prob     = 1.0
        self.flip_prob    = 0.5
        self.degrees      = 10.0
        self.translate    = 0.1
        self.mosaic_scale = (0.1, 2)
        self.mixup_scale  = (0.5, 1.5)
        self.shear        = 2.0
        self.perspective  = 0.0

        # ── Tracker ────────────────────────────────────────────────────────
        self.track_thresh = 0.6
        self.track_buffer = 30
        self.match_thresh = 0.9
        self.min_box_area = 100
        self.mot20        = False

        # ── Output ────────────────────────────────────────────────────────
        self.output_dir      = r"D:\mot_research\outputs"
        self.print_interval  = 20
        self.eval_interval   = 10

    def _compute_stage_channels(self):
        """
        Per-stage output channels of CSPDarknet's dark2-dark5, computed from
        self.width — NOT hardcoded. CSPDarknet's real channel formula
        (verified against Megvii-BaseDetection/YOLOX yolox/models/darknet.py):
            base_channels = int(width * 64)
            dark2 = base_channels * 2
            dark3 = base_channels * 4
            dark4 = base_channels * 8
            dark5 = base_channels * 16

        BUG HISTORY: this used to be hardcoded as {2: 128, 3: 256, 4: 512,
        5: 1024}, which is YOLOX-L's (width=1.00) channel scheme, not
        YOLOX-X's (width=1.25, used by this exp). That mismatch caused
        `WeatherConditionModule`/`GeneralizedALD` to be built with the wrong
        in_channels (128 instead of the real 160 for dark2), producing a
        "mat1 and mat2 shapes cannot be multiplied" crash the first time the
        modules actually ran inside the real backbone. Computing this from
        self.width instead of hardcoding means it can't silently drift out
        of sync again if the width multiplier ever changes.
        """
        base_channels = int(self.width * 64)
        return {
            2: base_channels * 2,
            3: base_channels * 4,
            4: base_channels * 8,
            5: base_channels * 16,
        }

    def get_model(self):
        from yolox.models import YOLOX, YOLOPAFPN, YOLOXHead
        from awtrack_modules import (
            WeatherConditionModule,
            GeneralizedALD,
            MultiConditionDSLLoss,
        )

        in_channels = [256, 512, 1024]
        backbone    = YOLOPAFPN(self.depth, self.width, in_channels=in_channels)
        head        = YOLOXHead(self.num_classes, self.width, in_channels=in_channels)
        model       = YOLOX(backbone, head)

        stage_channels = self._compute_stage_channels()

        # ── Bug #1 fix: attach to model.backbone.backbone (CSPDarknet) ─────
        if self.use_cond_module:
            model.backbone.backbone.cond_module = WeatherConditionModule(
                in_channels=stage_channels[2]
            )
            print("[AWTrack] WeatherConditionModule attached to backbone.backbone Stage 2")

        if self.use_ald:
            model.backbone.backbone.ald_modules = nn.ModuleDict({
                str(s): GeneralizedALD(in_channels=stage_channels[s], stride=1)
                for s in [2, 3, 4, 5]
            })
            print("[AWTrack] GeneralizedALD attached to backbone.backbone Stages 2-5")

        if self.use_dsl:
            model.dsl_loss_fn = MultiConditionDSLLoss(
                alpha=self.dsl_alpha,
                beta=self.dsl_beta,
                gamma=self.dsl_tv,
            )
            print("[AWTrack] MultiConditionDSLLoss attached")

        def init_yolo(M):
            for m in M.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eps = 1e-3
                    m.momentum = 0.03
        model.apply(init_yolo)

        self.model = model
        print(f"[AWTrack] Model ready | "
              f"CondModule={self.use_cond_module} | "
              f"ALD={self.use_ald} | "
              f"DSL={self.use_dsl}")
        return model

    def get_data_loader(self, batch_size, is_distributed, no_aug=False):
        """
        Paired dataloader for DSL training.
        batch_size must be a multiple of 6 (1 clean + 5 conditions).
        Each batch contains `batch_size // 6` scenes × 6 conditions.
        """
        from yolox.data import (
            MOTDataset, TrainTransform, YoloBatchSampler,
            DataLoader,
        )
        from awtrack_paired_sampler import PairedConditionSampler, PairedMOTDatasetWrapper

        assert batch_size % 6 == 0, (
            f"batch_size must be a multiple of 6 for DSL pairing. "
            f"Got {batch_size}. Use -b 24 (4 scenes) or -b 12 (2 scenes)."
        )
        scenes_per_step = batch_size // 6

        dataset = MOTDataset(
            data_dir=self.data_dir,
            json_file=self.train_ann,
            name="train",
            img_size=self.input_size,
            preproc=TrainTransform(
                max_labels=self.max_labels,
                p=self.flip_prob,
            ),
        )

        # ── DSL REQUIRES SPATIAL ALIGNMENT — Mosaic is INCOMPATIBLE with pairing ──
        # MosaicDetection.__getitem__(idx) independently stitches in 3 OTHER random
        # images and applies its own random rotation/scale/shear/translate on EVERY
        # call. PairedConditionSampler calls it once per condition per scene (6x),
        # each with fresh randomness — so the "clean"/"rain"/"fog"/... images DSL
        # receives as a "pair" would in fact be six different random mosaic
        # composites, not six weather-variants of the same frame. That silently
        # makes the DSL feature-alignment loss meaningless (it compares unrelated
        # scenes instead of the same scene under different weather), with no
        # crash and no visible symptom besides a DSL loss curve that looks
        # plausible but isn't measuring what it's supposed to.
        #
        # Fix: do NOT wrap in MosaicDetection for this exp. This costs some of
        # Mosaic's usual generalization benefit, but DSL's entire mechanism
        # depends on precise per-condition spatial correspondence, which mosaic
        # fundamentally breaks by design (compositing multiple unrelated scenes).
        # This mirrors why ByteTrack itself already disables mosaic for the last
        # `no_aug_epochs` — heavy scene-composition augmentation and precision
        # alignment don't mix.
        #
        # If you want Mosaic back later, it would need a custom mosaic given the
        # SAME 4 scene choices + SAME affine params for all 6 condition variants
        # of a group — real engineering work, intentionally out of scope here
        # given the timeline.

        # Wrap to expose .samples for the paired sampler — wraps the plain
        # MOTDataset directly now, NOT a MosaicDetection-wrapped one.
        wrapped = PairedMOTDatasetWrapper(dataset)

        sampler = PairedConditionSampler(
            samples=wrapped.samples,
            scenes_per_step=scenes_per_step,
            drop_incomplete=True,
            seed=0,
        )

        dataloader_kwargs = {
            "num_workers": 4,
            "pin_memory":  True,
            "batch_size":  batch_size,
            "sampler":     sampler,
            "drop_last":   True,
        }
        train_loader = DataLoader(wrapped, **dataloader_kwargs)
        return train_loader

    def get_eval_loader(self, batch_size, is_distributed, testdev=False):
        from yolox.data import MOTDataset, ValTransform

        valdataset = MOTDataset(
            data_dir=self.data_dir,
            json_file=self.val_ann,
            name="train",
            img_size=self.test_size,
            preproc=ValTransform(),
        )

        if is_distributed:
            batch_size = batch_size // torch.distributed.get_world_size()
            sampler = torch.utils.data.distributed.DistributedSampler(
                valdataset, shuffle=False
            )
        else:
            sampler = torch.utils.data.SequentialSampler(valdataset)

        val_loader = torch.utils.data.DataLoader(
            valdataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=4,
            pin_memory=True,
        )
        return val_loader

    def get_evaluator(self, batch_size, is_distributed, testdev=False):
        from yolox.evaluators import COCOEvaluator
        val_loader = self.get_eval_loader(batch_size, is_distributed, testdev)
        return COCOEvaluator(
            dataloader=val_loader,
            img_size=self.test_size,
            confthre=self.test_conf,
            nmsthre=self.nmsthre,
            num_classes=self.num_classes,
            testdev=testdev,
        )

    def get_trainer(self, args):
        """Return AWTrackTrainer instead of base Trainer."""
        from awtrack_trainer import AWTrackTrainer
        return AWTrackTrainer(self, args)
