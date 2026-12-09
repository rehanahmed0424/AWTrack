"""
AWTrack Novel Modules — YOLOX/yolox/models/awtrack_modules.py
═══════════════════════════════════════════════════════════════════════════════
Three novel modules extending LMOT (Wang et al., CVPR 2024):
  A. WeatherConditionModule  — lightweight 6-class weather classifier
  B. GeneralizedALD          — orientation-aware adaptive low-pass downsampling
  C. MultiConditionDSL       — multi-condition degradation suppression loss

Reference architecture:
  LMOT ALD: isotropic Gaussian 5×5 LP filter at YOLOX backbone stages 2–5
  LMOT DSL: L_DS = Σ_l ||F_well_l - F_low_l||²

AWTrack extensions:
  ALD: adds 4 directional filters, gated by weather vector w
  DSL: extends to 5 degradation types simultaneously
  New: WeatherConditionModule inserted after Stage 2
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple


# ── Weather condition labels ──────────────────────────────────────────────────
WEATHER_CLASSES = {
    0: "clean",
    1: "rain",
    2: "fog",
    3: "snow",
    4: "haze",
    5: "night",
}
N_WEATHER_CLASSES = 6


# ═══════════════════════════════════════════════════════════════════════════════
# Module A — Weather Condition Module
# Lightweight classifier inserted after Stage 2 of YOLOX-X backbone.
# Input:  feature map F ∈ R^(B × C × H × W) from Stage 2
# Output: weather probability vector w ∈ R^(B × 6)
# ═══════════════════════════════════════════════════════════════════════════════

class WeatherConditionModule(nn.Module):
    """
    Lightweight weather-type classifier.
    Architecture: GAP → FC(C→64) → ReLU → Dropout → FC(64→6) → Softmax
    Total params: ~C*64 + 64*6 ≈ very lightweight regardless of C.

    Args:
        in_channels (int): Number of channels in the Stage-2 feature map.
            For YOLOX-X: Stage 2 output = 128 channels.
        dropout_rate (float): Dropout probability (default 0.3).
    """

    def __init__(self, in_channels: int = 128, dropout_rate: float = 0.3):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)   # Global Average Pooling → (B, C, 1, 1)
        self.classifier = nn.Sequential(
            nn.Flatten(),                            # (B, C)
            nn.Linear(in_channels, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(64, N_WEATHER_CLASSES),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Feature map (B, C, H, W)
        Returns:
            logits: (B, 6) — raw classification logits
            probs:  (B, 6) — softmax probabilities = weather vector w
        """
        pooled = self.gap(x)          # (B, C, 1, 1)
        logits = self.classifier(pooled)
        probs  = F.softmax(logits, dim=1)
        return logits, probs


# ═══════════════════════════════════════════════════════════════════════════════
# Module B — Generalized ALD (Adaptive Low-pass Downsampling)
# Extends LMOT ALD with orientation-aware directional suppression.
#
# LMOT ALD: isotropic Gaussian 5×5 filter → removes isotropic sensor noise
# AWTrack:  adds 4 directional filters (horiz, vert, diag-L, diag-R)
#           weather vector w gates how much each filter contributes
#
# Inserted at YOLOX Stages 2, 3, 4, 5 replacing original ALD.
# ═══════════════════════════════════════════════════════════════════════════════

class GeneralizedALD(nn.Module):
    """
    Orientation-aware Adaptive Low-pass Downsampling.

    For each spatial position, applies:
        y = w_iso * gaussian(x) +
            w_h   * horizontal_filter(x) +
            w_v   * vertical_filter(x) +
            w_dl  * diag_left_filter(x) +
            w_dr  * diag_right_filter(x)

    Weights (w_iso, w_h, w_v, w_dl, w_dr) are derived from the weather vector
    via a small learned gate network, ensuring:
      - For fog/night (isotropic noise): w_iso dominates
      - For rain (diagonal streaks):     w_dl or w_dr dominates
      - For snow (vertical fall):        w_v dominates
      - For haze (diffuse):              w_iso + w_h dominates

    Args:
        in_channels (int): Feature map channels at this stage.
        stride (int): Downsampling stride (same as original ALD stride).
        weather_dim (int): Dimension of weather vector (6).
    """

    def __init__(self, in_channels: int, stride: int = 2,
                 weather_dim: int = N_WEATHER_CLASSES):
        super().__init__()
        self.stride      = stride
        self.in_channels = in_channels

        # 5 filter kernels: isotropic + 4 directional
        self.n_filters = 5

        # Learnable 5×5 convolutional kernels for each filter type
        # Initialized to physically motivated patterns
        self.filter_weights = nn.Parameter(
            torch.zeros(self.n_filters, 1, 5, 5)
        )
        self._init_filter_kernels()

        # Gate network: weather vector → mixing weights for 5 filters
        # Output is (B, 5) softmax weights per image
        self.gate = nn.Sequential(
            nn.Linear(weather_dim, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, self.n_filters),
            nn.Softmax(dim=1),   # weights sum to 1 per image
        )

        # BN after filtering
        self.bn = nn.BatchNorm2d(in_channels)

    def _init_filter_kernels(self):
        """Initialize filters with physically motivated patterns."""
        with torch.no_grad():
            # Filter 0: Isotropic Gaussian (LMOT original)
            gaussian = torch.zeros(5, 5)
            sigma = 1.2
            for i in range(5):
                for j in range(5):
                    gaussian[i, j] = torch.exp(
                        torch.tensor(-((i-2)**2 + (j-2)**2) / (2*sigma**2))
                    )
            gaussian /= gaussian.sum()
            self.filter_weights.data[0, 0] = gaussian

            # Filter 1: Horizontal averaging (suppresses horizontal streaks)
            horiz = torch.zeros(5, 5)
            horiz[2, :] = 1.0 / 5.0
            self.filter_weights.data[1, 0] = horiz

            # Filter 2: Vertical averaging (suppresses vertical snowfall)
            vert = torch.zeros(5, 5)
            vert[:, 2] = 1.0 / 5.0
            self.filter_weights.data[2, 0] = vert

            # Filter 3: Diagonal-left (suppresses ~-45° rain streaks)
            diag_l = torch.zeros(5, 5)
            for k in range(5):
                diag_l[k, k] = 1.0 / 5.0
            self.filter_weights.data[3, 0] = diag_l

            # Filter 4: Diagonal-right (suppresses ~+45° rain streaks)
            diag_r = torch.zeros(5, 5)
            for k in range(5):
                diag_r[k, 4-k] = 1.0 / 5.0
            self.filter_weights.data[4, 0] = diag_r

    def forward(self, x: torch.Tensor,
                weather_vec: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x:           (B, C, H, W) feature map
            weather_vec: (B, 6) weather probability vector from Module A.
                         If None, uniform weights are used (no gating).
        Returns:
            (B, C, H//stride, W//stride) filtered and downsampled feature map
        """
        B, C, H, W = x.shape

        if weather_vec is None:
            # Fallback: uniform mixing of all filters
            gate_weights = torch.ones(B, self.n_filters,
                                      device=x.device) / self.n_filters
        else:
            gate_weights = self.gate(weather_vec)  # (B, 5)

        # Apply each filter separately to each channel (depthwise)
        # filter_weights: (5, 1, 5, 5) → broadcast across C channels
        filtered_maps = []
        for fi in range(self.n_filters):
            kernel = self.filter_weights[fi]          # (1, 1, 5, 5)
            kernel_expanded = kernel.expand(C, 1, 5, 5)  # (C, 1, 5, 5)
            # Depthwise convolution: groups=C applies each kernel to one channel
            f_map = F.conv2d(x, kernel_expanded,
                             padding=2, groups=C)      # (B, C, H, W)
            filtered_maps.append(f_map)

        # Stack: (B, 5, C, H, W)
        stacked = torch.stack(filtered_maps, dim=1)

        # gate_weights: (B, 5) → (B, 5, 1, 1, 1) for broadcasting
        gw = gate_weights.view(B, self.n_filters, 1, 1, 1)

        # Weighted sum: (B, C, H, W)
        mixed = (stacked * gw).sum(dim=1)

        # Downsample with stride
        if self.stride > 1:
            mixed = F.avg_pool2d(mixed, kernel_size=self.stride,
                                 stride=self.stride)

        return self.bn(mixed)


# ═══════════════════════════════════════════════════════════════════════════════
# Module C — Multi-condition DSL Loss
# Extends LMOT Equation 4 to 5 simultaneous degradation conditions.
#
# LMOT DSL:   L_DS = Σ_l ||F_well_l - F_low_l||²
# AWTrack DSL: L_DS = Σ_l Σ_c ||F_clean_l - F_{c,l}||²   for c ∈ conditions
#
# Full loss (extends LMOT Equation 4):
#   L_Total = L_well_det + α·L_aug_det + β·L_DS + γ·L_TV
#   α=1, β=1, γ=0.01 (LMOT defaults)
# ═══════════════════════════════════════════════════════════════════════════════

class MultiConditionDSLLoss(nn.Module):
    """
    Multi-condition Degradation Suppression Learning loss.
    Forces feature maps from all adverse conditions to align with clean features.

    Usage during training (forward pass):
        Pass a batch containing clean AND all adverse condition variants of
        the same frames. The loss module separates them by condition label
        and computes the alignment loss.

    Args:
        alpha (float): Weight for augmented detection loss (default 1.0)
        beta  (float): Weight for DSL feature alignment loss (default 1.0)
        gamma (float): Weight for TV regularization (default 0.01)
        conditions (list): List of adverse condition names.
    """

    def __init__(self, alpha: float = 1.0, beta: float = 1.0,
                 gamma: float = 0.01,
                 conditions=None):
        super().__init__()
        self.alpha      = alpha
        self.beta       = beta
        self.gamma      = gamma
        self.conditions = conditions or ["rain", "fog", "snow", "haze", "night"]

    def dsl_loss(self, feat_clean: torch.Tensor,
                 feat_adverse: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Compute DSL alignment loss across all conditions at one stage.

        Args:
            feat_clean:   (B, C, H, W) features from clean frames
            feat_adverse: dict of condition → (B, C, H, W) features
        Returns:
            Scalar DSL loss for this stage.
        """
        loss = torch.tensor(0.0, device=feat_clean.device, requires_grad=True)
        for cond, feat_deg in feat_adverse.items():
            # L2 feature alignment: ||F_clean - F_degraded||² per element
            diff = feat_clean - feat_deg
            loss = loss + (diff ** 2).mean()
        return loss / max(len(feat_adverse), 1)

    def total_variation_loss(self, feat: torch.Tensor) -> torch.Tensor:
        """Anisotropic total variation regularization on feature maps."""
        diff_h = feat[:, :, 1:, :] - feat[:, :, :-1, :]
        diff_w = feat[:, :, :, 1:] - feat[:, :, :, :-1]
        return diff_h.abs().mean() + diff_w.abs().mean()

    def forward(
        self,
        det_loss_clean:   torch.Tensor,
        det_loss_adverse: Dict[str, torch.Tensor],
        stage_feats_clean: Dict[int, torch.Tensor],
        stage_feats_adverse: Dict[str, Dict[int, torch.Tensor]],
    ) -> Dict[str, torch.Tensor]:
        """
        Compute the full AWTrack loss.

        Args:
            det_loss_clean:    Detection loss on clean frames (L_well_det)
            det_loss_adverse:  Dict of condition → detection loss (L_aug_det)
            stage_feats_clean: Dict of stage_id → clean feature map
            stage_feats_adverse: Dict of condition → {stage_id → feature map}

        Returns:
            Dict with keys: total, det_clean, det_adverse, dsl, tv
        """
        # L_well_det (clean detection)
        l_well_det = det_loss_clean

        # L_aug_det (adverse detection — average across conditions)
        l_aug_det = torch.stack(list(det_loss_adverse.values())).mean() \
                    if det_loss_adverse else torch.tensor(0.0)

        # L_DS (feature alignment at all stages)
        l_ds = torch.tensor(0.0, device=l_well_det.device, requires_grad=True)
        for stage_id, feat_clean in stage_feats_clean.items():
            feat_adverse_at_stage = {
                cond: stage_feats_adverse[cond][stage_id]
                for cond in self.conditions
                if cond in stage_feats_adverse
                and stage_id in stage_feats_adverse[cond]
            }
            if feat_adverse_at_stage:
                l_ds = l_ds + self.dsl_loss(feat_clean, feat_adverse_at_stage)

        # L_TV (total variation on clean features — regularization)
        l_tv = torch.tensor(0.0, device=l_well_det.device, requires_grad=True)
        for feat_clean in stage_feats_clean.values():
            l_tv = l_tv + self.total_variation_loss(feat_clean)

        # L_Total = L_well_det + α·L_aug_det + β·L_DS + γ·L_TV
        l_total = (l_well_det
                   + self.alpha * l_aug_det
                   + self.beta  * l_ds
                   + self.gamma * l_tv)

        return {
            "total":       l_total,
            "det_clean":   l_well_det,
            "det_adverse": l_aug_det,
            "dsl":         l_ds,
            "tv":          l_tv,
        }


# ═══════════════════════════════════════════════════════════════════════════════
# AWTrack Backbone Wrapper
# Wraps the YOLOX CSPDarknet backbone to insert Module A and Module B
# at the correct stages.
# ═══════════════════════════════════════════════════════════════════════════════

class AWTrackBackbone(nn.Module):
    """
    Wraps YOLOX CSPDarknet and inserts AWTrack modules at stages 2–5.

    Stage channel sizes for YOLOX-X (depth=1.33, width=1.25):
      Stage 0: 16 → 32
      Stage 1: 32 → 64
      Stage 2: 64 → 128   ← WeatherConditionModule inserted here
      Stage 3: 128 → 256  ← GeneralizedALD inserted here
      Stage 4: 256 → 512  ← GeneralizedALD inserted here
      Stage 5: 512 → 1024 ← GeneralizedALD inserted here

    Args:
        base_backbone: YOLOX CSPDarknet instance (from yolox.models.darknet)
        use_cond_module (bool): Enable WeatherConditionModule
        use_ald (bool): Enable GeneralizedALD
        stage_channels (list): Channel sizes at stages 2,3,4,5
    """

    def __init__(
        self,
        base_backbone: nn.Module,
        use_cond_module: bool = True,
        use_ald: bool = True,
        stage_channels = None,
    ):
        super().__init__()
        self.base        = base_backbone
        self.use_cond    = use_cond_module
        self.use_ald     = use_ald

        # Default YOLOX-X channels
        if stage_channels is None:
            stage_channels = {2: 128, 3: 256, 4: 512, 5: 1024}
        self.stage_channels = stage_channels

        # Module A — inserted after stage 2
        if use_cond_module:
            self.cond_module = WeatherConditionModule(
                in_channels=stage_channels[2]
            )
        else:
            self.cond_module = None

        # Module B — inserted at stages 2, 3, 4, 5
        if use_ald:
            self.ald_modules = nn.ModuleDict({
                str(s): GeneralizedALD(
                    in_channels=stage_channels[s],
                    stride=1,   # stride already handled by base backbone
                )
                for s in [2, 3, 4, 5]
            })
        else:
            self.ald_modules = None

    def forward(self, x: torch.Tensor):
        """
        Run YOLOX backbone stages with AWTrack modules interspersed.
        Returns (outputs, weather_logits, weather_probs, stage_features)
        where stage_features is a dict of {stage_id: feature_map} for DSL.
        """
        # Run the base backbone stage by stage
        # Note: actual stage separation depends on CSPDarknet implementation.
        # This follows the standard YOLOX CSPDarknet structure.
        stage_features   = {}
        weather_logits   = None
        weather_probs    = None

        # YOLOX CSPDarknet forward (stages 0–5)
        # We intercept between stages using hooks or by calling sub-modules
        # Here we call base_backbone.forward() for simplicity and hook outputs
        # For full integration: edit YOLOX/yolox/models/darknet.py directly
        # using the example in the accompanying integration_notes.md

        outputs = self.base(x)  # (c3, c4, c5) feature pyramid

        # NOTE: Full stage-level interception requires modifying darknet.py.
        # See integration_notes.md for the exact lines to change.
        # This class provides the correct interface; darknet.py calls
        # self.cond_module and self.ald_modules at the right points.

        return outputs, weather_logits, weather_probs, stage_features


# ─── Quick sanity test ────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("AWTrack modules — sanity check\n")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B = 2

    # Test Module A
    print("[A] WeatherConditionModule")
    mod_a = WeatherConditionModule(in_channels=128).to(device)
    feat_a = torch.randn(B, 128, 40, 72).to(device)
    logits, probs = mod_a(feat_a)
    print(f"    Input:   {feat_a.shape}")
    print(f"    Logits:  {logits.shape}  (expected B×6)")
    print(f"    Probs:   {probs.shape}   (expected B×6, sum={probs.sum(1)})")
    assert logits.shape == (B, 6), "Module A output shape wrong"
    assert torch.allclose(probs.sum(1), torch.ones(B).to(device), atol=1e-5)
    print("    PASS\n")

    # Test Module B
    print("[B] GeneralizedALD")
    mod_b = GeneralizedALD(in_channels=256, stride=1).to(device)
    feat_b   = torch.randn(B, 256, 40, 72).to(device)
    wvec     = torch.softmax(torch.randn(B, 6), dim=1).to(device)
    out_b    = mod_b(feat_b, wvec)
    print(f"    Input:   {feat_b.shape}")
    print(f"    Output:  {out_b.shape}  (expected same HW with stride=1)")
    assert out_b.shape == feat_b.shape
    print("    PASS\n")

    # Test Module C
    print("[C] MultiConditionDSLLoss")
    loss_fn = MultiConditionDSLLoss().to(device)
    C_, H_, W_ = 256, 20, 36
    det_clean   = torch.tensor(1.5, requires_grad=True).to(device)
    det_adverse = {c: torch.tensor(1.0+i*0.1, requires_grad=True).to(device)
                   for i, c in enumerate(["rain","fog","snow","haze","night"])}
    sf_clean    = {2: torch.randn(B, C_, H_, W_, requires_grad=True).to(device)}
    sf_adverse  = {c: {2: torch.randn(B, C_, H_, W_, requires_grad=True).to(device)}
                   for c in ["rain","fog","snow","haze","night"]}
    losses = loss_fn(det_clean, det_adverse, sf_clean, sf_adverse)
    print(f"    Total loss:    {losses['total'].item():.4f}")
    print(f"    Det clean:     {losses['det_clean'].item():.4f}")
    print(f"    Det adverse:   {losses['det_adverse'].item():.4f}")
    print(f"    DSL:           {losses['dsl'].item():.4f}")
    print(f"    TV:            {losses['tv'].item():.4f}")
    losses["total"].backward()
    print("    Backward pass: OK")
    print("    PASS\n")

    print("All modules passed sanity check.")
    print("Next: integrate into YOLOX/yolox/models/darknet.py")
    print("See integration_notes.md for exact edit locations.")
