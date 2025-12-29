import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class CLIPModel(nn.Module):
    def __init__(
            self,
            input_dim_img: int = 1024,
            input_dim_txt: int = 1024,
            embed_dim: int = 512,
            dropout: float = 0.1
    ):
        super().__init__()

        self.visual_head = nn.Sequential(
            nn.Linear(input_dim_img, 2048),
            nn.LayerNorm(2048),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2048, input_dim_img),
            nn.LayerNorm(input_dim_img),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(input_dim_img, embed_dim)
        )

        self.text_head = nn.Sequential(
            nn.Linear(input_dim_txt, 2048),
            nn.LayerNorm(2048),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2048, input_dim_txt),
            nn.LayerNorm(input_dim_txt),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(input_dim_txt, embed_dim)
        )

        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    def forward(self, img_feats, txt_feats):
        img_emb = self.visual_head(img_feats)
        txt_emb = self.text_head(txt_feats)

        img_emb = F.normalize(img_emb, p=2, dim=-1)
        txt_emb = F.normalize(txt_emb, p=2, dim=-1)

        return img_emb, txt_emb

    def compute_loss(self, img_emb, txt_emb):
        logit_scale = self.logit_scale.exp().clamp(max=100)

        logits = logit_scale * (img_emb @ txt_emb.t())

        batch_size = logits.shape[0]
        labels = torch.arange(batch_size, device=logits.device, dtype=torch.long)

        loss_i2t = F.cross_entropy(logits, labels)
        loss_t2i = F.cross_entropy(logits.t(), labels)

        return (loss_i2t + loss_t2i) / 2