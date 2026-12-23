"""The model: kana (and the text before the cursor) in, text out, one character at a time.

Two designs with the same building blocks, compared in stage 4:

- "prefix": one stack of layers over context, kana and text in a row. The context and kana
  see each other in both directions; the text sees them and the text before it.
- "encdec": an encoder reads context and kana in both directions, once; a smaller decoder
  writes the text, looking at the encoder's output. Writing a character costs only the
  decoder's layers.

Building blocks, all from open research: RMSNorm before each part, rotary positions, SwiGLU,
normalised queries and keys, no biases, input and output characters sharing one table. Kana
and text also get their place in the reading and in the answer as learned vectors, since the
two run side by side.
"""

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from kanaformer import vocab

PLACES = 192  # places with a vector of their own; later ones share the last


@dataclass
class Config:
    kind: str = "encdec"  # or "prefix"
    vocab: int = 0
    width: int = 512
    heads: int = 8
    encoder_layers: int = 5
    decoder_layers: int = 2
    hidden: int = 0  # of the feed-forward part; 0: 8/3 of the width

    def __post_init__(self):
        self.vocab = self.vocab or vocab.size()
        self.hidden = self.hidden or (self.width * 8 // 3 + 63) // 64 * 64

    def dict(self):
        return asdict(self)


def rotary(length, dim, base=10000.0):
    angle = torch.outer(torch.arange(length).float(), base ** (-torch.arange(0, dim, 2).float() / dim))
    return angle.cos(), angle.sin()


def rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)


class Attention(nn.Module):
    def __init__(self, c: Config, cross=False):
        super().__init__()
        self.heads, self.cross = c.heads, cross
        self.q = nn.Linear(c.width, c.width, bias=False)
        self.k = nn.Linear(c.width, c.width, bias=False)
        self.v = nn.Linear(c.width, c.width, bias=False)
        self.out = nn.Linear(c.width, c.width, bias=False)
        self.q_norm = nn.RMSNorm(c.width // c.heads, eps=1e-6)
        self.k_norm = nn.RMSNorm(c.width // c.heads, eps=1e-6)

    def split(self, x):
        return x.view(x.shape[0], x.shape[1], self.heads, -1).transpose(1, 2)

    def forward(self, x, rope, memory=None, mask=None, causal=False):
        source = memory if self.cross else x
        q, k, v = self.q_norm(self.split(self.q(x))), self.k_norm(self.split(self.k(source))), self.split(self.v(source))
        if not self.cross:
            n = x.shape[1]
            cos, sin = rope[0][:n], rope[1][:n]
            q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        y = F.scaled_dot_product_attention(q.type_as(v), k.type_as(v), v, attn_mask=mask, is_causal=causal)
        return self.out(y.transpose(1, 2).reshape(x.shape))


class FeedForward(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.gate = nn.Linear(c.width, c.hidden, bias=False)
        self.up = nn.Linear(c.width, c.hidden, bias=False)
        self.out = nn.Linear(c.hidden, c.width, bias=False)

    def forward(self, x):
        return self.out(F.silu(self.gate(x)) * self.up(x))


class Layer(nn.Module):
    def __init__(self, c: Config, cross=False):
        super().__init__()
        self.attn_norm, self.attn = nn.RMSNorm(c.width, eps=1e-6), Attention(c)
        self.cross_norm, self.cross = (nn.RMSNorm(c.width, eps=1e-6), Attention(c, cross=True)) if cross else (None, None)
        self.ff_norm, self.ff = nn.RMSNorm(c.width, eps=1e-6), FeedForward(c)

    def forward(self, x, rope, mask=None, causal=False, memory=None, memory_mask=None):
        x = x + self.attn(self.attn_norm(x), rope, mask=mask, causal=causal)
        if self.cross is not None:
            x = x + self.cross(self.cross_norm(x), rope, memory=memory, mask=memory_mask)
        return x + self.ff(self.ff_norm(x))


class Kanaformer(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.config = c
        self.chars = nn.Embedding(c.vocab, c.width)
        self.kana_place = nn.Embedding(PLACES, c.width)
        self.text_place = nn.Embedding(PLACES, c.width)
        if c.kind == "encdec":
            self.encoder = nn.ModuleList(Layer(c) for _ in range(c.encoder_layers))
            self.encoder_norm = nn.RMSNorm(c.width, eps=1e-6)
        self.decoder = nn.ModuleList(Layer(c, cross=c.kind == "encdec") for _ in range(c.decoder_layers))
        self.norm = nn.RMSNorm(c.width, eps=1e-6)
        cos, sin = rotary(512, c.width // c.heads)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        depth = c.encoder_layers * (c.kind == "encdec") + c.decoder_layers
        for name, p in self.named_parameters():
            if p.dim() == 2:
                small = name.endswith("out.weight")  # the last matrix of each part
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * depth) if small else 0.02)

    def parameters_count(self):
        return sum(p.numel() for p in self.parameters())

    def read(self, src):
        """Characters of the source as vectors: kana after <kana> also get their place.

        Where <kana> is, by its smallest position rather than by counting along the row (the
        first version): the compiler can make a count into a kernel that takes ptxas minutes and
        gigabytes, depending on the first batch (2026-12-20). The numbers are the same."""
        at = torch.arange(src.shape[1], device=src.device)
        start = torch.where(src == vocab.KANA, at, src.shape[1]).amin(1, keepdim=True)
        place = (at - start).clamp(0, PLACES - 1)
        return self.chars(src) + self.kana_place(place) * (at >= start).unsqueeze(-1)

    def encode(self, src):
        mask = (src != vocab.PAD)[:, None, None, :]
        x, rope = self.read(src), (self.cos, self.sin)
        for layer in self.encoder:
            x = layer(x, rope, mask=mask)
        return self.encoder_norm(x), mask

    def write(self, inp, memory, mask):
        place = torch.arange(inp.shape[1], device=inp.device).clamp(max=PLACES - 1)
        x, rope = self.chars(inp) + self.text_place(place), (self.cos, self.sin)
        for layer in self.decoder:
            x = layer(x, rope, causal=True, memory=memory, memory_mask=mask)
        return self.norm(x)

    def joined(self, seq, prefix):
        n = seq.shape[1]
        at = torch.arange(n, device=seq.device)
        in_prefix = at[None, :] < prefix[:, None]
        kana = ((seq == vocab.KANA).cumsum(1) * in_prefix)
        kana_place = (kana.cumsum(1) - 1).clamp(0, PLACES - 1)
        text_place = (at[None, :] - prefix[:, None]).clamp(0, PLACES - 1)
        x = self.chars(seq) + self.kana_place(kana_place) * kana.unsqueeze(-1) \
            + self.text_place(text_place) * (~in_prefix).unsqueeze(-1)
        mask = (in_prefix[:, None, :] | (at[None, None, :] <= at[None, :, None]))[:, None]
        rope = (self.cos, self.sin)
        for layer in self.decoder:
            x = layer(x, rope, mask=mask)
        return self.norm(x)

    def forward(self, *batch):
        """Vectors for every place where a character may be written; logits() turns them into
        scores. batch: (src, inp) for encdec, (seq, prefix) for prefix."""
        if self.config.kind == "encdec":
            src, inp = batch
            return self.write(inp, *self.encode(src))
        return self.joined(*batch)

    def logits(self, hidden):
        return F.linear(hidden, self.chars.weight)

    @torch.no_grad()
    def convert(self, sources, longest=None):
        """The most likely text, character by character, for a list of source token arrays."""
        from kanaformer.train.data import padded
        device = self.chars.weight.device
        n = len(sources)
        size = max(len(s) for s in sources)
        if longest is None:  # text is hardly ever longer than its kana
            longest = min(max(len(s) - int((s == vocab.KANA).argmax()) for s in sources) + 4, PLACES)
        lengths = torch.tensor([len(s) for s in sources], device=device)
        encdec = self.config.kind == "encdec"
        seq = torch.full((n, padded(size) + (0 if encdec else longest + 1)), vocab.PAD, device=device)
        for j, s in enumerate(sources):
            seq[j, :len(s)] = torch.as_tensor(s.astype("int64"), device=device)
        rows = torch.arange(n, device=device)
        text = torch.full((n, longest + 1), vocab.PAD, device=device)
        text[:, 0] = vocab.OUT
        if encdec:
            memory, mask = self.encode(seq)
        else:
            seq[rows, lengths] = vocab.OUT
        done = torch.zeros(n, dtype=torch.bool, device=device)
        for t in range(longest):
            if encdec:
                h = self.write(text[:, :t + 1], memory, mask)[:, -1]
            else:
                h = self.joined(seq[:, :size + t + 1], lengths)[rows, lengths + t]
            scores = self.logits(h).float()
            scores[:, :vocab.EOS] = -torch.inf
            scores[:, vocab.EOS + 1:len(vocab.SPECIAL)] = -torch.inf
            best = scores.argmax(-1).masked_fill(done, vocab.PAD)
            text[:, t + 1] = best
            if not encdec:
                seq[rows, lengths + t + 1] = best
            done |= best == vocab.EOS
            if done.all():
                break
        return [vocab.decode(row) for row in text[:, 1:].tolist()]
