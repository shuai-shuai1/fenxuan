from typing import Optional

import torch
from torch import nn

from ModernTCN import ModernTCNnew


class SoftFusionTCN(nn.Module):
    """
    Late-fusion model:
      main branch  : baseline ModernTCN backbone token features
      prior branch : small MLP over priors
      fusion head  : concat(main, prior) -> logits
    """

    def __init__(
        self,
        prior_dim: int,
        prior_hidden: int = 64,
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
        self.prior_hidden = int(prior_hidden)
        self.num_classes = int(num_classes)
        self.head_dropout = float(head_dropout)

        self._token_feature_dim: Optional[int] = None
        self._cached_main_tokens: Optional[torch.Tensor] = None

        self.prior_encoder: Optional[nn.Module] = None
        self.fusion_head: Optional[nn.Module] = None

        if not hasattr(self.main_model, "classificationhead"):
            raise RuntimeError("main_model has no classificationhead; cannot hook token features.")
        self._hook_handle = self.main_model.classificationhead.register_forward_hook(
            self._capture_main_tokens
        )

    def _capture_main_tokens(self, _module, inputs, _output):
        # inputs[0] is token feature before baseline classification linear layer.
        self._cached_main_tokens = inputs[0]

    @property
    def token_feature_dim(self) -> Optional[int]:
        return self._token_feature_dim

    def probe_and_build_heads(self, sample_x_main: torch.Tensor) -> int:
        """
        Probe baseline token feature dim dynamically and initialize fusion heads.
        Must be called before optimizer construction to ensure all params are registered.
        """
        was_training = self.training
        self.eval()
        with torch.no_grad():
            _ = self.main_model(sample_x_main)
        if self._cached_main_tokens is None:
            raise RuntimeError("failed to capture main token features during probe.")
        token_dim = int(self._cached_main_tokens.shape[-1])
        self._token_feature_dim = token_dim
        self._build_fusion_modules(token_dim)
        if was_training:
            self.train()
        return token_dim

    def _build_fusion_modules(self, token_dim: int):
        if self.prior_encoder is not None and self.fusion_head is not None:
            return
        self.prior_encoder = nn.Sequential(
            nn.Linear(self.prior_dim, self.prior_hidden),
            nn.GELU(),
            nn.LayerNorm(self.prior_hidden),
            nn.Linear(self.prior_hidden, self.prior_hidden),
            nn.GELU(),
        )
        self.fusion_head = nn.Sequential(
            nn.Dropout(self.head_dropout),
            nn.Linear(token_dim + self.prior_hidden, self.num_classes),
        )
        # Dynamic modules are created after model.to(device) in training setup;
        # explicitly align them to main branch device.
        device = next(self.main_model.parameters()).device
        self.prior_encoder.to(device)
        self.fusion_head.to(device)

    def forward(self, x_main: torch.Tensor, x_prior: torch.Tensor) -> torch.Tensor:
        _ = self.main_model(x_main)
        if self._cached_main_tokens is None:
            raise RuntimeError("main token features not captured.")
        main_tokens = self._cached_main_tokens

        if self.fusion_head is None or self.prior_encoder is None:
            token_dim = int(main_tokens.shape[-1])
            self._token_feature_dim = token_dim
            self._build_fusion_modules(token_dim)

        if x_prior.shape[:2] != main_tokens.shape[:2]:
            raise ValueError(
                f"shape mismatch: main={tuple(main_tokens.shape)}, prior={tuple(x_prior.shape)}"
            )

        prior_tokens = self.prior_encoder(x_prior)
        fused = torch.cat([main_tokens, prior_tokens], dim=-1)
        logits = self.fusion_head(fused)
        return logits

    def close(self):
        if hasattr(self, "_hook_handle") and self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None

    def __del__(self):
        self.close()
