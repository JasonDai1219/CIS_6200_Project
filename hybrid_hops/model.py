"""Hybrid Transformer: pre-LayerNorm blocks, width 128, 4 heads, RoPE, MLP 512.

A local layer ('L') attends to itself and the W - 1 tokens before it; a global layer ('G')
attends to itself and all tokens before it. Same model as in cis6200_exp_CDE.ipynb.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def rope_cache(N, hd, device):
    inv = 1.0 / (10000 ** (torch.arange(0, hd, 2, device=device).float() / hd))
    f = torch.outer(torch.arange(N, device=device).float(), inv)
    return f.cos(), f.sin()


def apply_rope(x, cos, sin):
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


class Block(nn.Module):
    def __init__(self, D, H, kind):
        super().__init__()
        self.H, self.kind = H, kind
        self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.proj = nn.Linear(D, D, bias=False)
        self.mlp = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))

    def forward(self, x, masks, cos, sin):
        B, N, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, N, 3, self.H, D // self.H).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=masks[self.kind])
        x = x + self.proj(a.transpose(1, 2).reshape(B, N, D))
        return x + self.mlp(self.ln2(x))


class HybridTransformer(nn.Module):
    """pattern: layer order from bottom to top, e.g. 'LLLLLLGG'.

    marker_everywhere: add the hop-count marker's embedding to every position
    (used for k-hop in the fixed-budget runs, so that local-only models can see it).
    """

    def __init__(self, vocab, pattern, W, D=128, H=4, marker_everywhere=False):
        super().__init__()
        assert len(pattern) > 0 and set(pattern) <= {"L", "G"}
        self.W, self.D, self.H, self.pattern = max(W, 1), D, H, pattern
        self.marker_everywhere = marker_everywhere
        self.emb = nn.Embedding(vocab, D)
        self.blocks = nn.ModuleList([Block(D, H, c) for c in pattern])
        self.lnf = nn.LayerNorm(D)
        self.head = nn.Linear(D, vocab)

    def forward(self, x):
        N = x.shape[1]
        i = torch.arange(N, device=x.device)
        causal = i[None, :] <= i[:, None]
        masks = {"G": causal, "L": causal & (i[:, None] - i[None, :] < self.W)}
        cos, sin = rope_cache(N, self.D // self.H, x.device)
        h = self.emb(x)
        if self.marker_everywhere:
            h = h + self.emb(x[:, :1])
        for b in self.blocks:
            h = b(h, masks, cos, sin)
        return self.head(self.lnf(h))
