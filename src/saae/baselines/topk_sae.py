"""TopK Sparse Autoencoder baseline.

Model structure adapted from goodfire-ai/sae-manifold's ``BatchTopKSAE`` (MIT License);
a standard training loop is added here.  TopK/BatchTopK objective: Bussmann, Leask &
Nanda 2024, "BatchTopK Sparse Autoencoders" (arXiv:2412.06410).  This is the linear,
atomic dictionary the atlas is contrasted against — on a curved manifold it fragments
the concept across many localized atoms (dilution).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TopKSAE(nn.Module):
    def __init__(self, d_in: int, d_sae: int, k: int):
        super().__init__()
        self.d_in, self.d_sae, self.k = d_in, d_sae, int(k)
        self.encoder = nn.Linear(d_in, d_sae)
        self.decoder = nn.Linear(d_sae, d_in, bias=False)
        self.b_dec = nn.Parameter(torch.zeros(d_in))
        with torch.no_grad():
            self.decoder.weight.copy_(F.normalize(torch.randn(d_in, d_sae), dim=0))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pre = F.relu(self.encoder(x - self.b_dec))
        if self.k >= self.d_sae:
            return pre
        top = pre.topk(self.k, dim=-1)
        z = torch.zeros_like(pre)
        z.scatter_(-1, top.indices, top.values)
        return z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.decoder.weight.T + self.b_dec

    def forward(self, x: torch.Tensor):
        z = self.encode(x)
        return self.decode(z), z

    def decoder_matrix(self):
        """Decoder atoms as a (d_sae, d_in) numpy array."""
        return self.decoder.weight.detach().T.cpu().numpy()


def train_topk_sae(X: torch.Tensor, d_sae: int, k: int, steps: int = 3000,
                   bs: int = 512, lr: float = 1e-3, seed: int = 0) -> TopKSAE:
    torch.manual_seed(seed)
    sae = TopKSAE(X.shape[1], d_sae, k)
    with torch.no_grad():
        sae.b_dec.copy_(X.mean(0))
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    n = X.shape[0]
    for _ in range(steps):
        idx = torch.randint(0, n, (bs,))
        x_hat, _ = sae(X[idx])
        loss = ((x_hat - X[idx]) ** 2).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():                       # keep decoder atoms unit-norm
            sae.decoder.weight.div_(sae.decoder.weight.norm(dim=0, keepdim=True).clamp_min(1e-8))
    return sae
