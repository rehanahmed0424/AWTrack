#!/usr/bin/env python3
"""
awtrack_trainer.py  —  AWTrackTrainer  (v2, LMOT-correct)

Changes vs v1:
  - Removed forward hooks on dark2/3/4/5 (they captured pre-ALD raw features,
    which is architecturally wrong per the LMOT paper).
  - DSL now reads model.backbone.backbone._stage_feats, which darknet.py (patched
    by Cell 5f) writes AFTER ALD runs on each stage. This matches the paper:
    DSL supervises post-ALD feature alignment, not raw CSPDarknet outputs.
  - No other behavioural changes: AMP, optimizer, LR schedule, logging all unchanged.

Batch layout (guaranteed by PairedConditionSampler):
  Every 6 consecutive indices = (clean, rain, fog, snow, haze, night) of same scene.
  batch_size must be a multiple of 6; enforced by assertion in get_data_loader().

Forward pass per step:
  1. Split batch into 6 sub-batches of size batch_size//6 (one per condition).
  2. Run clean sub-batch → det_loss_clean, backbone stores _stage_feats (post-ALD).
  3. Snapshot _stage_feats as stage_feats_clean.
  4. For each of 5 adverse conditions: same forward, snapshot _stage_feats.
  5. Call model.dsl_loss_fn with all paired features.
  6. total_loss = mean(all det losses) + dsl_loss. Backprop once.

Place at /kaggle/working/scripts/awtrack_trainer.py
Cell 5 copies it to /kaggle/working/ByteTrack/yolox/core/awtrack_trainer.py
"""

from __future__ import annotations

import time
from typing import Dict

import torch
import torch.nn as nn

from yolox.core import Trainer

CONDITIONS     = ["clean", "rain", "fog", "snow", "haze", "night"]
NUM_CONDITIONS = len(CONDITIONS)  # 6


class AWTrackTrainer(Trainer):
    """
    Extends ByteTrack Trainer with DSL loss.

    Only train_one_iter() is overridden. Everything else (optimizer,
    LR schedule, AMP scaler, EMA, checkpointing, DDP) is inherited.
    """

    # ── No __init__ override needed — Trainer.__init__ is sufficient ────────────

    def before_epoch(self):
        # PairedConditionSampler reseeds its per-epoch shuffle from
        # (self.seed + self._epoch), but nothing was calling set_epoch(), so
        # self._epoch stayed 0 forever and every epoch shuffled scenes into
        # batches in the EXACT same order. Pairing correctness wasn't affected
        # (each batch still contains valid clean+adverse groups), but batch
        # composition diversity across the ~20 epochs was needlessly capped.
        sampler = getattr(self.train_loader, "sampler", None)
        if sampler is not None and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(self.epoch)
        super().before_epoch()

    # ── Core override ────────────────────────────────────────────────────────────

    def train_one_iter(self):
        iter_start = time.time()

        # ── 1. Fetch batch ───────────────────────────────────────────────────────
        inps, targets = self.prefetcher.next()
        inps    = inps.to(self.data_type)
        targets = targets.to(self.data_type)
        targets.requires_grad = False
        # Applies the random multi-scale resize configured via exp.random_size —
        # skipping this (as the previous version did) silently disables
        # multi-scale training entirely.
        inps, targets = self.exp.preprocess(inps, targets, self.input_size)
        data_end = time.time()

        batch_size = inps.shape[0]

        # ── 2. Guard: if batch isn't paired, fall back to standard single pass ───
        if batch_size % NUM_CONDITIONS != 0:
            # Should not happen during normal training — PairedConditionSampler
            # enforces the multiple-of-6 contract. This path exists as a safety
            # valve so a partial last batch (if drop_last=False somehow) doesn't
            # crash, it just skips DSL for that step.
            with torch.cuda.amp.autocast(enabled=self.amp_training):
                outputs = self.model(inps, targets)
            loss = outputs["total_loss"]
            self.optimizer.zero_grad()
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            if self.use_model_ema:
                self.ema_model.update(self.model)
            self._update_lr_schedule()
            self._log(outputs, iter_start, data_end)
            return

        scenes = batch_size // NUM_CONDITIONS

        # ── 3. Reshape into (scenes, 6, C, H, W) ────────────────────────────────
        # NOTE: this assumes every consecutive block of 6 samples is EXACTLY
        # (clean, rain, fog, snow, haze, night) in that order, per the contract
        # with PairedConditionSampler. This is unverified from this file alone —
        # if the sampler's yield order ever drifts from CONDITIONS above, this
        # silently mislabels which condition's features go into the DSL loss,
        # with no crash and no visible symptom other than degraded/odd results.
        # Worth a runtime assertion against sample metadata (e.g. filename or
        # condition_id in the dataset annotations) if that's available cheaply.
        C, H, W = inps.shape[1], inps.shape[2], inps.shape[3]
        inps_4d    = inps.view(scenes, NUM_CONDITIONS, C, H, W)
        targets_4d = targets.view(scenes, NUM_CONDITIONS, *targets.shape[1:])

        cspdarknet = self.model.backbone.backbone  # type: ignore[attr-defined]
        dsl_fn     = getattr(self.model, 'dsl_loss_fn', None)

        det_losses: Dict[str, torch.Tensor]                  = {}
        stage_feats: Dict[str, Dict[int, torch.Tensor]]      = {}

        # ── 4. One forward pass per condition ────────────────────────────────────
        for cond_idx, condition in enumerate(CONDITIONS):
            sub_inps    = inps_4d[:, cond_idx].contiguous()
            sub_targets = targets_4d[:, cond_idx].contiguous()

            with torch.cuda.amp.autocast(enabled=self.amp_training):
                outputs = self.model(sub_inps, sub_targets)

            det_losses[condition] = outputs["total_loss"]

            # _stage_feats is written by the Cell-5f-patched darknet.py
            # AFTER ALD runs on each stage — these are post-ALD features.
            if hasattr(cspdarknet, '_stage_feats') and cspdarknet._stage_feats:
                stage_feats[condition] = {
                    s: feat.clone()
                    for s, feat in cspdarknet._stage_feats.items()
                }
            else:
                stage_feats[condition] = {}

        # ── 5. DSL loss ──────────────────────────────────────────────────────────
        dsl_loss_val = torch.tensor(0.0, device=inps.device)

        if dsl_fn is not None and stage_feats.get("clean"):
            stage_feats_adverse = {
                c: stage_feats[c] for c in CONDITIONS[1:] if c in stage_feats
            }
            with torch.cuda.amp.autocast(enabled=self.amp_training):
                dsl_out = dsl_fn(
                    det_loss_clean   = det_losses["clean"],
                    det_loss_adverse = {c: det_losses[c] for c in CONDITIONS[1:]},
                    stage_feats_clean   = stage_feats["clean"],
                    stage_feats_adverse = stage_feats_adverse,
                )
            raw = dsl_out.get("dsl", dsl_out.get("total", torch.tensor(0.0)))
            dsl_loss_val = raw if isinstance(raw, torch.Tensor) else torch.tensor(float(raw))

        # ── 6. Combined loss + backward ──────────────────────────────────────────
        mean_det = torch.stack(list(det_losses.values())).mean()
        total    = mean_det + dsl_loss_val

        self.optimizer.zero_grad()
        self.scaler.scale(total).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        if self.use_model_ema:
            self.ema_model.update(self.model)
        self._update_lr_schedule()

        # ── 7. Logging ───────────────────────────────────────────────────────────
        # Patch the last outputs dict so the inherited logger sees useful values.
        outputs["total_loss"] = total.detach()
        outputs["det_loss"]   = mean_det.detach()
        outputs["dsl_loss"]   = dsl_loss_val.detach()
        self._log(outputs, iter_start, data_end)

    # ── Private helpers ──────────────────────────────────────────────────────────

    def _update_lr_schedule(self):
        # YOLOX's LRScheduler has no .step() — it exposes update_lr(iters),
        # which returns a float LR that must be assigned to each param group
        # by hand. This matches the real ByteTrack/YOLOX Trainer.train_one_iter().
        lr = self.lr_scheduler.update_lr(self.progress_in_iter + 1)
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr

    def _log(self, outputs, iter_start, data_end):
        if not hasattr(self, 'meter'):
            return
        iter_end = time.time()
        self.meter.update(
            iter_time = iter_end  - iter_start,
            data_time = data_end  - iter_start,
            lr        = self.optimizer.param_groups[0]["lr"],
            **{k: v.item() if isinstance(v, torch.Tensor) else v
               for k, v in outputs.items()},
        )
        if self.rank == 0:
            if (self.progress_in_iter + 1) % self.exp.print_interval == 0:
                left  = self.max_iter - self.progress_in_iter - 1
                eta   = self.meter["iter_time"].global_avg * left
                h, m  = divmod(int(eta), 3600)
                m     = m // 60
                self.logger.info(
                    f"epoch {self.epoch}/{self.max_epoch}  "
                    f"iter {self.progress_in_iter + 1}/{self.max_iter}  "
                    f"loss={outputs.get('total_loss', 0):.3f}  "
                    f"det={outputs.get('det_loss', 0):.3f}  "
                    f"dsl={outputs.get('dsl_loss', 0):.4f}  "
                    f"lr={self.optimizer.param_groups[0]['lr']:.6f}  "
                    f"ETA={h}h{m:02d}m"
                )
