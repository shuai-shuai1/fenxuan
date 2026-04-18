from typing import Dict

import torch
from torch import nn

from config import NUM_CLASSES, resolve_paths
from utils import ensure_in_path


paths = resolve_paths()
ensure_in_path(paths.baseline_root)
from ModernTCN import ModernTCNnew  # noqa: E402


class TwoStageFusionModel(nn.Module):
    """
    Method identity is fixed:
      1) baseline-like backbone produces main token features
      2) prior-guided attention enhances Stage2 main classification chain
      3) soft prior bias is fused by a rejectable reliability gate

    logits_fused = logits_main_attn + g_prior * delta_prior
    """

    def __init__(
        self,
        input_channels: int = 5,
        d_model: int = 128,
        ffn_ratio: int = 2,
        num_layers: int = 24,
        large_sizes: int = 51,
        small_size: int = 5,
        head_dropout: float = 0.5,
        stem: bool = False,
        entropy_off_threshold: float = 0.90,
        gate_bias_init: float = -1.2,
        gate_attn_bias_init: float = -0.2,
        quality_floor: float = 0.15,
        quality_conf_weight: float = 0.6,
        quality_margin_weight: float = 0.4,
        prior_suppress_floor: float = 0.05,
        attn_suppress_floor: float = 0.30,
        num_prior_tokens: int = 2,
        attn_heads: int = 8,
        use_attention: bool = True,
        g_prior_cap: float = 0.35,
        g_attn_cap: float = 0.30,
        g_attn_floor: float = 0.01,
        enable_rcvg: bool = True,
        rcvg_cutoff: float = 0.70,
        rcvg_temp: float = 0.12,
        rcvg_max_suppress: float = 0.08,
        rcvg_min_keep: float = 0.92,
    ):
        super().__init__()
        self.num_classes = NUM_CLASSES
        self.entropy_off_threshold = float(entropy_off_threshold)
        self.input_channels = int(input_channels)
        self.d_model = int(d_model)
        self.main_token_dim = int(input_channels * d_model)
        self.use_stem = bool(stem)
        self.num_prior_tokens = int(num_prior_tokens)
        self.use_attention = bool(use_attention)
        self.g_prior_cap = float(g_prior_cap)
        self.g_attn_cap = float(g_attn_cap)
        self.quality_floor = float(max(0.0, min(0.9, quality_floor)))
        self.quality_conf_weight = float(max(0.0, quality_conf_weight))
        self.quality_margin_weight = float(max(0.0, quality_margin_weight))
        self.prior_suppress_floor = float(max(0.0, min(1.0, prior_suppress_floor)))
        self.attn_suppress_floor = float(max(0.0, min(1.0, attn_suppress_floor)))
        self.g_attn_floor = float(max(0.0, min(g_attn_cap, g_attn_floor)))
        self.enable_rcvg = bool(enable_rcvg)
        self.rcvg_cutoff = float(max(0.0, min(1.0, rcvg_cutoff)))
        self.rcvg_temp = float(max(1e-3, rcvg_temp))
        self.rcvg_max_suppress = float(max(0.0, min(0.50, rcvg_max_suppress)))
        self.rcvg_min_keep = float(max(0.50, min(1.0, rcvg_min_keep)))

        weight_sum = self.quality_conf_weight + self.quality_margin_weight
        if weight_sum <= 1e-8:
            self.quality_conf_weight = 1.0
            self.quality_margin_weight = 0.0
            weight_sum = 1.0
        self.quality_conf_weight /= weight_sum
        self.quality_margin_weight /= weight_sum

        self.main_model = ModernTCNnew(
            M=input_channels,
            num_classes=self.num_classes,
            D=d_model,
            large_sizes=large_sizes,
            ffn_ratio=ffn_ratio,
            num_layers=num_layers,
            small_size=small_size,
            backbone_dropout=0.0,
            head_dropout=head_dropout,
            stem=stem,
        )

        # Create attention modules only when use_attention=True.
        if self.use_attention:
            self.prior_to_tokens = nn.Sequential(
                nn.Linear(self.num_classes + 4, 128),
                nn.GELU(),
                nn.LayerNorm(128),
                nn.Linear(128, self.num_prior_tokens * self.main_token_dim),
            )
            self.prior_guided_attn = nn.MultiheadAttention(
                embed_dim=self.main_token_dim,
                num_heads=attn_heads,
                batch_first=True,
            )
            self.attn_post_norm = nn.LayerNorm(self.main_token_dim)
            self.gate_attn = nn.Sequential(
                nn.Linear(self.num_classes + 4, 32),
                nn.GELU(),
                nn.LayerNorm(32),
                nn.Linear(32, 1),
            )
        else:
            self.prior_to_tokens = None
            self.prior_guided_attn = None
            self.attn_post_norm = None
            self.gate_attn = None

        self.delta_prior = nn.Sequential(
            nn.Linear(self.num_classes + 2, 64),
            nn.GELU(),
            nn.LayerNorm(64),
            nn.Linear(64, self.num_classes),
        )
        self.gate_prior = nn.Sequential(
            nn.Linear(self.num_classes + 4, 32),
            nn.GELU(),
            nn.LayerNorm(32),
            nn.Linear(32, 1),
        )
        if isinstance(self.gate_prior[-1], nn.Linear):
            nn.init.zeros_(self.gate_prior[-1].weight)
            nn.init.constant_(self.gate_prior[-1].bias, float(gate_bias_init))
        if self.gate_attn is not None and isinstance(self.gate_attn[-1], nn.Linear):
            nn.init.zeros_(self.gate_attn[-1].weight)
            nn.init.constant_(self.gate_attn[-1].bias, float(gate_attn_bias_init))

        self.last_gate_prior: torch.Tensor = None
        self.last_gate_attn: torch.Tensor = None
        self.last_gate_quality: torch.Tensor = None
        self.last_gate_hard_mask: torch.Tensor = None
        self.last_prior_suppress: torch.Tensor = None
        self.last_nonfinite_repair: torch.Tensor = None
        self.last_rcvg_keep_mean: torch.Tensor = None
        self.last_rcvg_keep_min: torch.Tensor = None
        self.last_rcvg_suppress_mean: torch.Tensor = None
        self.last_rcvg_high_weight_mean: torch.Tensor = None
        self.last_rcvg_active_ratio: torch.Tensor = None

    def _validate_prior_inputs(self, prior_vec: torch.Tensor, prior_meta: torch.Tensor) -> None:
        if prior_vec.ndim != 2 or int(prior_vec.shape[1]) != self.num_classes:
            raise ValueError(f"prior_vec must be [B,{self.num_classes}], got {tuple(prior_vec.shape)}")
        if prior_meta.ndim != 2 or int(prior_meta.shape[1]) < 4:
            raise ValueError(f"prior_meta must be [B,4+], got {tuple(prior_meta.shape)}")

    def _sanitize_prior_inputs(self, prior_vec: torch.Tensor, prior_meta: torch.Tensor):
        """
        Hard safety anchor:
        - non-finite prior values are neutralized
        - broken prior rows are auto-fallback (hard reject)
        """
        prior_bad = ~torch.isfinite(prior_vec).all(dim=1)
        meta_bad = ~torch.isfinite(prior_meta[:, :4]).all(dim=1)
        any_bad = prior_bad | meta_bad

        prior_vec = torch.nan_to_num(
            prior_vec,
            nan=1.0 / self.num_classes,
            posinf=1.0 / self.num_classes,
            neginf=1.0 / self.num_classes,
        )
        row_sum = prior_vec.sum(dim=1, keepdim=True)
        zero_row = row_sum.squeeze(-1) <= 1e-12
        if torch.any(zero_row):
            prior_vec[zero_row] = 1.0 / self.num_classes
            row_sum = prior_vec.sum(dim=1, keepdim=True)
        prior_vec = prior_vec / torch.clamp(row_sum, min=1e-8)

        # [conf, ent, all_noise, fallback, ...]
        prior_meta = prior_meta.clone()
        prior_meta[:, 0] = torch.nan_to_num(prior_meta[:, 0], nan=0.0, posinf=0.0, neginf=0.0)
        prior_meta[:, 1] = torch.nan_to_num(prior_meta[:, 1], nan=1.0, posinf=1.0, neginf=1.0)
        prior_meta[:, 2] = torch.nan_to_num(prior_meta[:, 2], nan=1.0, posinf=1.0, neginf=1.0)
        prior_meta[:, 3] = torch.nan_to_num(prior_meta[:, 3], nan=1.0, posinf=1.0, neginf=1.0)
        if torch.any(any_bad):
            prior_meta[any_bad, 2] = 1.0
            prior_meta[any_bad, 3] = 1.0
        return prior_vec, prior_meta

    def _extract_main_tokens(self, x_main: torch.Tensor) -> torch.Tensor:
        """
        Return main Stage2 token features [B, L, M*D] before classification head.
        This keeps backbone identity while allowing in-chain attention enhancement.
        """
        if self.use_stem:
            if x_main.ndim != 3:
                raise ValueError(f"stem=True expects x_main [B,L,M], got {tuple(x_main.shape)}")
            bsz, seq_len, channels = x_main.shape
            if int(channels) != self.input_channels:
                raise ValueError(f"x_main channels mismatch: {channels}!={self.input_channels}")
            x = x_main.permute(0, 2, 1).unsqueeze(2)  # [B, M, 1, L]
            x = x.reshape(bsz * self.input_channels, 1, seq_len)
            x_emb = self.main_model.stem(x)  # [B*M, D, L]
            x_emb = x_emb.reshape(bsz, self.input_channels, self.d_model, seq_len)
        else:
            if x_main.ndim != 4:
                raise ValueError(f"stem=False expects x_main [B,L,M,D], got {tuple(x_main.shape)}")
            bsz, seq_len, channels, emb_dim = x_main.shape
            if int(channels) != self.input_channels:
                raise ValueError(f"x_main channels mismatch: {channels}!={self.input_channels}")
            if int(emb_dim) != self.d_model:
                raise ValueError(f"x_main emb dim mismatch: {emb_dim}!={self.d_model}")
            x_emb = x_main.permute(0, 2, 3, 1)  # [B, M, D, L]

        x_emb = self.main_model.stages(x_emb)  # [B, M, D, L]
        bsz, _, _, seq_len = x_emb.shape
        tokens = x_emb.reshape(bsz, self.main_token_dim, seq_len).permute(0, 2, 1)  # [B, L, M*D]
        return tokens

    def _compute_reliability_from_meta(self, prior_meta: torch.Tensor):
        conf = torch.clamp(prior_meta[:, 0], 0.0, 1.0)
        ent = torch.clamp(prior_meta[:, 1], 0.0, 1.0)
        all_noise = torch.clamp(prior_meta[:, 2], 0.0, 1.0)
        fallback = torch.clamp(prior_meta[:, 3], 0.0, 1.0)
        margin = (
            torch.clamp(prior_meta[:, 4], 0.0, 1.0)
            if int(prior_meta.shape[1]) > 4
            else torch.zeros_like(conf)
        )
        hard_ok = ((all_noise < 0.5) & (fallback < 0.5) & (ent < self.entropy_off_threshold)).float()
        quality_conf = conf * (1.0 - ent)
        quality_mix = torch.clamp(
            self.quality_conf_weight * quality_conf + self.quality_margin_weight * margin,
            min=0.0,
            max=1.0,
        )
        quality = torch.where(
            hard_ok > 0.5,
            self.quality_floor + (1.0 - self.quality_floor) * quality_mix,
            torch.zeros_like(quality_mix),
        )
        return conf, ent, all_noise, fallback, margin, hard_ok, quality

    def _apply_rcvg(self, x_main: torch.Tensor, quality: torch.Tensor) -> torch.Tensor:
        # RCVG only applies to WVEmb input path [B, L, M, D]. Stem path remains untouched.
        if (not self.enable_rcvg) or self.use_stem or (x_main.ndim != 4):
            self.last_rcvg_keep_mean = torch.as_tensor(1.0, device=x_main.device if torch.is_tensor(x_main) else "cpu")
            self.last_rcvg_keep_min = torch.as_tensor(1.0, device=x_main.device if torch.is_tensor(x_main) else "cpu")
            self.last_rcvg_suppress_mean = torch.as_tensor(0.0, device=x_main.device if torch.is_tensor(x_main) else "cpu")
            self.last_rcvg_high_weight_mean = torch.as_tensor(0.0, device=x_main.device if torch.is_tensor(x_main) else "cpu")
            self.last_rcvg_active_ratio = torch.as_tensor(0.0, device=x_main.device if torch.is_tensor(x_main) else "cpu")
            return x_main

        bsz, _, _, emb_dim = x_main.shape
        if int(emb_dim) != self.d_model:
            self.last_rcvg_keep_mean = torch.as_tensor(1.0, device=x_main.device)
            self.last_rcvg_keep_min = torch.as_tensor(1.0, device=x_main.device)
            self.last_rcvg_suppress_mean = torch.as_tensor(0.0, device=x_main.device)
            self.last_rcvg_high_weight_mean = torch.as_tensor(0.0, device=x_main.device)
            self.last_rcvg_active_ratio = torch.as_tensor(0.0, device=x_main.device)
            return x_main

        q = torch.clamp(quality, 0.0, 1.0)
        d_norm = torch.linspace(0.0, 1.0, steps=emb_dim, device=x_main.device, dtype=x_main.dtype)
        high_weight = torch.sigmoid((d_norm - self.rcvg_cutoff) / self.rcvg_temp)  # [D], high dims -> larger weight
        suppress = self.rcvg_max_suppress * (1.0 - q)  # [B]
        keep = 1.0 - suppress.view(-1, 1) * high_weight.view(1, -1)  # [B, D]
        keep = torch.clamp(keep, min=self.rcvg_min_keep, max=1.0)
        x_main = x_main * keep.view(bsz, 1, 1, emb_dim)

        self.last_rcvg_keep_mean = keep.mean()
        self.last_rcvg_keep_min = keep.min()
        self.last_rcvg_suppress_mean = suppress.mean()
        self.last_rcvg_high_weight_mean = high_weight.mean()
        self.last_rcvg_active_ratio = (suppress > 1e-6).float().mean()
        return x_main

    def forward(
        self,
        x_main: torch.Tensor,
        prior_vec: torch.Tensor,
        prior_meta: torch.Tensor,
        force_g_zero: bool = False,
        return_aux: bool = False,
    ):
        self._validate_prior_inputs(prior_vec=prior_vec, prior_meta=prior_meta)
        prior_vec, prior_meta = self._sanitize_prior_inputs(prior_vec=prior_vec, prior_meta=prior_meta)
        conf, ent, all_noise, fallback, margin, hard_ok, quality = self._compute_reliability_from_meta(prior_meta)
        x_main = self._apply_rcvg(x_main=x_main, quality=quality)
        tokens_main = self._extract_main_tokens(x_main)
        bsz, seq_len, _ = tokens_main.shape

        # Main-only anchor logits (baseline-like path).
        logits_main_anchor = self.main_model.classificationhead(tokens_main)
        with torch.no_grad():
            anchor_prob = torch.softmax(logits_main_anchor.mean(dim=1), dim=-1)
            anchor_conf, anchor_cls = torch.max(anchor_prob, dim=-1)
            prior_cls = torch.argmax(prior_vec.detach(), dim=-1)
            agree = (anchor_cls == prior_cls).float()
            # If anchor is confident and disagrees with prior, suppress prior influence.
            prior_suppress = torch.where(agree > 0.5, torch.ones_like(anchor_conf), 1.0 - anchor_conf)
            prior_suppress = torch.clamp(prior_suppress, min=self.prior_suppress_floor, max=1.0)

        # Prior-guided attention in Stage2 main feature chain.
        gate_in = torch.cat([prior_vec, prior_meta[:, :4]], dim=1)
        if self.use_attention:
            g_attn_learned = torch.sigmoid(self.gate_attn(gate_in)).squeeze(-1)
            # Keep attention branch less aggressively suppressed than prior-bias branch.
            prior_suppress_attn = torch.clamp(
                0.5 + 0.5 * prior_suppress,
                min=self.attn_suppress_floor,
                max=1.0,
            )
            g_attn_raw = g_attn_learned * hard_ok * quality * prior_suppress_attn
            g_attn = torch.where(
                hard_ok > 0.5,
                torch.clamp(g_attn_raw, min=self.g_attn_floor, max=self.g_attn_cap),
                torch.zeros_like(g_attn_raw),
            )
            prior_tokens = self.prior_to_tokens(gate_in).view(bsz, self.num_prior_tokens, self.main_token_dim)
            prior_tokens = torch.nan_to_num(prior_tokens, nan=0.0, posinf=0.0, neginf=0.0)
            prior_tokens = torch.clamp(prior_tokens, min=-12.0, max=12.0)
            attn_out, _ = self.prior_guided_attn(
                query=tokens_main,
                key=prior_tokens,
                value=prior_tokens,
                need_weights=False,
            )
            attn_out = torch.nan_to_num(attn_out, nan=0.0, posinf=0.0, neginf=0.0)
            attn_delta = g_attn.view(-1, 1, 1) * attn_out
            attn_delta = torch.nan_to_num(attn_delta, nan=0.0, posinf=0.0, neginf=0.0)
            tokens_attn = self.attn_post_norm(tokens_main + attn_delta)
        else:
            g_attn = torch.zeros_like(conf)
            tokens_attn = tokens_main
        bad_tokens = ~torch.isfinite(tokens_attn).flatten(1).all(dim=1)
        if torch.any(bad_tokens):
            tokens_attn = tokens_attn.clone()
            tokens_attn[bad_tokens] = tokens_main[bad_tokens]
        logits_main_attn = self.main_model.classificationhead(tokens_attn)
        bad_logits_main_attn = ~torch.isfinite(logits_main_attn).flatten(1).all(dim=1)
        if torch.any(bad_logits_main_attn):
            logits_main_attn = logits_main_attn.clone()
            logits_main_attn[bad_logits_main_attn] = logits_main_anchor[bad_logits_main_attn]

        # Rejectable late fusion prior bias branch.
        delta_in = torch.cat([prior_vec, conf.unsqueeze(-1), ent.unsqueeze(-1)], dim=1)
        delta_window = self.delta_prior(delta_in)
        delta_window = torch.nan_to_num(delta_window, nan=0.0, posinf=0.0, neginf=0.0)
        delta_window = torch.clamp(delta_window, min=-12.0, max=12.0)
        delta_token = delta_window.unsqueeze(1).expand(-1, seq_len, -1)
        g_prior_learned = torch.sigmoid(self.gate_prior(gate_in)).squeeze(-1)
        g_prior = g_prior_learned * hard_ok * quality * prior_suppress
        g_prior = torch.nan_to_num(g_prior, nan=0.0, posinf=0.0, neginf=0.0)
        g_prior = torch.clamp(g_prior, min=0.0, max=self.g_prior_cap)

        if force_g_zero:
            g_prior = torch.zeros_like(g_prior)
            g_attn = torch.zeros_like(g_attn)
            tokens_attn = tokens_main
            logits_main_attn = self.main_model.classificationhead(tokens_attn)

        prior_delta = g_prior.view(-1, 1, 1) * delta_token
        prior_delta = torch.nan_to_num(prior_delta, nan=0.0, posinf=0.0, neginf=0.0)
        logits = logits_main_attn + prior_delta
        bad_logits = ~torch.isfinite(logits).flatten(1).all(dim=1)
        if torch.any(bad_logits):
            logits = logits.clone()
            logits[bad_logits] = logits_main_anchor[bad_logits]
        self.last_nonfinite_repair = bad_logits.float()

        self.last_gate_prior = g_prior
        self.last_gate_attn = g_attn
        self.last_gate_quality = quality
        self.last_gate_hard_mask = hard_ok
        self.last_prior_suppress = prior_suppress
        if return_aux:
            return {
                "logits": logits,
                "logits_anchor": logits_main_anchor,
                "logits_main_attn": logits_main_attn,
                "g_prior": g_prior,
                "g_attn": g_attn,
            }
        return logits

    @torch.no_grad()
    def debug_gate_stats(self) -> Dict[str, float]:
        if self.last_gate_prior is None:
            return {
                "g_prior_mean": 0.0,
                "g_prior_min": 0.0,
                "g_prior_max": 0.0,
                "g_attn_mean": 0.0,
                "g_attn_min": 0.0,
                "g_attn_max": 0.0,
                "quality_mean": 0.0,
                "quality_min": 0.0,
                "quality_max": 0.0,
                "hard_ok_ratio": 0.0,
                "prior_suppress_mean": 0.0,
                "nonfinite_repair_ratio": 0.0,
                "rcvg_keep_mean": 1.0,
                "rcvg_keep_min": 1.0,
                "rcvg_suppress_mean": 0.0,
                "rcvg_high_weight_mean": 0.0,
                "rcvg_active_ratio": 0.0,
            }
        return {
            "g_prior_mean": float(self.last_gate_prior.mean().item()),
            "g_prior_min": float(self.last_gate_prior.min().item()),
            "g_prior_max": float(self.last_gate_prior.max().item()),
            "g_attn_mean": float(self.last_gate_attn.mean().item()),
            "g_attn_min": float(self.last_gate_attn.min().item()),
            "g_attn_max": float(self.last_gate_attn.max().item()),
            "quality_mean": float(self.last_gate_quality.mean().item()),
            "quality_min": float(self.last_gate_quality.min().item()),
            "quality_max": float(self.last_gate_quality.max().item()),
            "hard_ok_ratio": float(self.last_gate_hard_mask.mean().item()),
            "prior_suppress_mean": float(self.last_prior_suppress.mean().item()) if self.last_prior_suppress is not None else 0.0,
            "nonfinite_repair_ratio": float(self.last_nonfinite_repair.mean().item()) if self.last_nonfinite_repair is not None else 0.0,
            "rcvg_keep_mean": float(self.last_rcvg_keep_mean.item()) if self.last_rcvg_keep_mean is not None else 1.0,
            "rcvg_keep_min": float(self.last_rcvg_keep_min.item()) if self.last_rcvg_keep_min is not None else 1.0,
            "rcvg_suppress_mean": float(self.last_rcvg_suppress_mean.item()) if self.last_rcvg_suppress_mean is not None else 0.0,
            "rcvg_high_weight_mean": float(self.last_rcvg_high_weight_mean.item()) if self.last_rcvg_high_weight_mean is not None else 0.0,
            "rcvg_active_ratio": float(self.last_rcvg_active_ratio.item()) if self.last_rcvg_active_ratio is not None else 0.0,
        }
