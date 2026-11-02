"""Prepared feature adapter; not enabled in existing active policies."""
import torch
from torch import nn

class PositionHistoryEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.network=nn.Sequential(nn.Linear(30,64),nn.GELU(),nn.Linear(64,128))
        nn.init.zeros_(self.network[-1].weight);nn.init.zeros_(self.network[-1].bias)
    def forward(self,history):
        if history.shape[-1]!=30 or not torch.isfinite(history).all():raise ValueError('Finite30dim position history required')
        valid=history[...,24:]
        if not ((valid==0)|(valid==1)).all():raise ValueError('Explicit binary history validity required')
        values=history[...,:24].reshape(*history.shape[:-1],6,4)
        if (values*(1-valid.unsqueeze(-1))).any():raise ValueError('Absent history must be zero with validity mask')
        return self.network(history)
