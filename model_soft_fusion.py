from typing import Dict, Tuple

import torch
from torch import nn

from ModernTCN import ModernTCNnew


class SoftFusionTCN(nn.Module):
    """
    Strict residual late fusion model.

    logits = logits_main + g * delta_prior

    Constraints:
      - logits_main is strictly [B, L, C]
      - delta_prior is explicitly expanded to [B, L, C]
      - when force_g_zero=True, model strictly degrades to baseline main branch
    """

    def __init__(
        self,
        prior_dim: int,
        q_ext_dim: int,
        prior_hidden: int = 64,
        gate_hidden: int = 32,
        gate_bias_init: float = -2.0,
        num_classes: int = 12,
        input_channels: int = 5,
        d_model: int = 128,
        ffn_ratio: int = 2,
        num_layers: int = 24,
        large_sizes: int = 51,
        small_size: int = 5,
        backbone_dropout: float = 0.0,
        head_dropout: float = 0.5,
        stem: bool = False,
    ):
        super().__init__()
        self.main_model = ModernTCNnew(
            M=input_channels,
            num_classes=num_classes,
            D=d_model,
            large_sizes=large_sizes,
            ffn_ratio=ffn_ratio,
            num_layers=num_layers,
            small_size=small_size,
            backbone_dropout=backbone_dropout,
            head_dropout=head_dropout,
            stem=stem,
        )
        self.prior_dim = int(prior_dim)
        self.q_ext_dim = int(q_ext_dim)
        self.num_classes = int(num_classes)

        self.delta_prior_mlp = nn.Sequential(
            nn.Linear(self.prior_dim, int(prior_hidden)),
            nn.GELU(),
            nn.LayerNorm(int(prior_hidden)),
            nn.Linear(int(prior_hidden), self.num_classes),
        )
        self.gate_mlp = nn.Sequential(
            nn.Linear(self.prior_dim + self.q_ext_dim, int(gate_hidden)),
            nn.GELU(),
            nn.LayerNorm(int(gate_hidden)),
            nn.Linear(int(gate_hidden), 1),
        )

        # Conservative gate init: low-open at training start.
        gate_out = self.gate_mlp[-1]
        if isinstance(gate_out, nn.Linear):
            nn.init.zeros_(gate_out.weight)
            nn.init.constant_(gate_out.bias, float(gate_bias_init))

        self.last_logits_main: torch.Tensor = None
        self.last_delta_prior: torch.Tensor = None
        self.last_gate_window: torch.Tensor = None
        self.last_gate_full: torch.Tensor = None

    def _validate_shapes(
        self,
        logits_main: torch.Tensor,
        prior_vec: torch.Tensor,
        q_ext: torch.Tensor,
    ) -> Tuple[int, int, int]:
        if logits_main.ndim != 3:
            raise ValueError(f"logits_main must be rank-3 [B,L,C], got {tuple(logits_main.shape)}")
        bsz, seq_len, num_classes = int(logits_main.shape[0]), int(logits_main.shape[1]), int(logits_main.shape[2])
        if num_classes != self.num_classes:
            raise ValueError(
                f"logits_main class dim mismatch: got C={num_classes}, expected {self.num_classes}"
            )
        if prior_vec.ndim != 2 or int(prior_vec.shape[0]) != bsz or int(prior_vec.shape[1]) != self.prior_dim:
            raise ValueError(
                "prior_vec shape mismatch: "
                f"got {tuple(prior_vec.shape)}, expected [B,{self.prior_dim}] with B={bsz}"
            )
        if q_ext.ndim != 2 or int(q_ext.shape[0]) != bsz or int(q_ext.shape[1]) != self.q_ext_dim:
            raise ValueError(
                "q_ext shape mismatch: "
                f"got {tuple(q_ext.shape)}, expected [B,{self.q_ext_dim}] with B={bsz}"
            )
        return bsz, seq_len, num_classes

    def forward(
        self,
        x_main: torch.Tensor,
        prior_vec: torch.Tensor,
        q_ext: torch.Tensor,
        force_g_zero: bool = False,
    ) -> torch.Tensor:
        logits_main = self.main_model(x_main)
        bsz, seq_len, num_classes = self._validate_shapes(logits_main, prior_vec, q_ext)

        delta_prior_window = self.delta_prior_mlp(prior_vec)
        if delta_prior_window.ndim != 2 or int(delta_prior_window.shape[0]) != bsz or int(delta_prior_window.shape[1]) != num_classes:
            raise ValueError(
                "delta_prior_window shape mismatch: "
                f"got {tuple(delta_prior_window.shape)}, expected [B,C]=[{bsz},{num_classes}]"
            )

        delta_prior = (
            delta_prior_window.unsqueeze(1)
            .expand(-1, seq_len, -1)
            .contiguous()
        )
        if delta_prior.shape != logits_main.shape:
            raise ValueError(
                f"delta_prior/logits_main mismatch: delta={tuple(delta_prior.shape)} main={tuple(logits_main.shape)}"
            )

        gate_in = torch.cat([prior_vec, q_ext], dim=-1)
        g_window = torch.sigmoid(self.gate_mlp(gate_in))
        if g_window.ndim != 2 or int(g_window.shape[0]) != bsz or int(g_window.shape[1]) != 1:
            raise ValueError(
                f"g_window shape mismatch: got {tuple(g_window.shape)}, expected [B,1] with B={bsz}"
            )
        if force_g_zero:
            g_window = torch.zeros_like(g_window)

        g_full = g_window.view(bsz, 1, 1).expand(-1, seq_len, num_classes).contiguous()
        if g_full.shape != logits_main.shape:
            raise ValueError(
                f"g_full/logits_main mismatch: g={tuple(g_full.shape)} main={tuple(logits_main.shape)}"
            )

        logits = logits_main + g_full * delta_prior

        # Cache tensors for loss logging / diagnostics.
        self.last_logits_main = logits_main
        self.last_delta_prior = delta_prior
        self.last_gate_window = g_window
        self.last_gate_full = g_full
        return logits

    @torch.no_grad()
    def verify_force_zero_degrade(
        self,
        x_main: torch.Tensor,
        prior_vec: torch.Tensor,
        q_ext: torch.Tensor,
        atol: float = 1e-6,
    ) -> Dict[str, float]:
        was_training = self.training
        self.eval()
        logits_main = self.main_model(x_main)
        logits_zero = self.forward(
            x_main=x_main,
            prior_vec=prior_vec,
            q_ext=q_ext,
            force_g_zero=True,
        )
        if was_training:
            self.train()
        max_abs = float(torch.max(torch.abs(logits_zero - logits_main)).item())
        return {
            "max_abs": max_abs,
            "passed": float(max_abs < float(atol)),
        }
