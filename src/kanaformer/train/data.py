"""Training examples, made from the reading files as training goes.

An example is what JIME will ask of the model: the text before the cursor (or none), the kana
typed, and the text wanted. From each training sentence one example is made:

- the whole sentence, or (piece_share of the time) a run of its words cut out of the middle,
  because people convert a phrase at a time (駅まで | にいく);
- with context_share of them given the text before it: the start of its own sentence for a
  piece, then the sentences before it in the document, at most max_context characters.

A share of the examples (supervised_share) comes from the Tatoeba and Claude sentences.

The order is fixed by the seed: the row groups of all reading files are shuffled, and every
CHUNK_GROUPS of them make a chunk (about 700,000 examples), shuffled again. Training can stop
anywhere and continue at the same batch.
"""

import functools
from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from kanaformer import vocab
from kanaformer.paths import cache

CHUNK_GROUPS = 16
SENTENCE_END = tuple("。！？!?…」』）)♪")
COLUMNS = ["sentences", "readings", "target", "wt", "wr"]


@dataclass
class Mix:
    piece_share: float = 0.4
    context_share: float = 0.5
    max_context: int = 64
    max_kana: int = 128
    supervised_share: float = 0.1
    claude_share: float = 0.25  # of the supervised examples


class Sentences:
    """Some sentences in document order as flat token arrays."""

    def __init__(self, texts, readings, usable, doc, wt, wr, w_off):
        # A sentence that does not end like one is followed by a line break in the context.
        null = np.array([t is None for t in texts], dtype=bool)
        shown = ["" if t is None else t if t.endswith(SENTENCE_END) else t + vocab.NL_CHAR for t in texts]
        size = np.array([0 if t is None else len(t) for t in texts], dtype=np.int64)
        self.text = vocab.encode("".join(shown))
        self.start = np.concatenate([[0], np.cumsum([len(s) for s in shown])])[:-1].astype(np.int64)
        self.end = self.start + size
        kana = [r or "" for r in readings]
        self.kana = vocab.encode("".join(kana))
        self.kana_start = np.concatenate([[0], np.cumsum([len(s) for s in kana])]).astype(np.int64)
        # where the context of each sentence may begin: its document, after the last gap
        new = np.ones(len(texts), dtype=bool)
        new[1:] = (doc[1:] != doc[:-1]) | null[:-1]
        self.run = np.maximum.accumulate(np.where(new, self.start, 0))
        self.w_off = w_off.astype(np.int64)
        self.text_at = np.concatenate([[0], np.cumsum(wt, dtype=np.int64)])
        self.kana_at = np.concatenate([[0], np.cumsum(wr, dtype=np.int64)])
        bad_t = np.concatenate([[0], np.cumsum(self.text == vocab.UNK)])
        bad_k = np.concatenate([[0], np.cumsum(self.kana == vocab.UNK)])
        known = (bad_t[self.end] == bad_t[self.start]) & (bad_k[self.kana_start[1:]] == bad_k[self.kana_start[:-1]])
        self.usable = np.flatnonzero(usable & known & ~null)

    def examples(self, which, rng, mix: Mix):
        """(source, target) token arrays for the given sentences: <ctx> context <kana> kana, and text."""
        n = len(which)
        piece = rng.random(n) < mix.piece_share
        context = rng.random(n) < mix.context_share
        u = rng.random((n, 5))
        head, mid = np.array([vocab.CTX], np.uint16), np.array([vocab.KANA], np.uint16)
        sources, targets = [], []
        for k, i in enumerate(which):
            w0, w1 = self.w_off[i], self.w_off[i + 1]
            a, b = w0, w1
            if piece[k] and w1 - w0 > 1:
                if u[k, 0] > 0.3:
                    a = w0 + 1 + int(u[k, 1] * (w1 - w0 - 1))
                if u[k, 2] > 0.4 or a == w0:
                    b = a + 1 + int(u[k, 3] * min(12, w1 - a))
            limit = self.kana_at[a] + mix.max_kana
            if self.kana_at[b] > limit:
                b = max(a + 1, np.searchsorted(self.kana_at[a:b + 1], limit, side="right") - 1 + a)
                if self.kana_at[b] > limit:
                    continue
            t0 = self.start[i] + self.text_at[a] - self.text_at[w0]
            t1 = self.start[i] + self.text_at[b] - self.text_at[w0]
            k0 = self.kana_start[i] + self.kana_at[a] - self.kana_at[w0]
            k1 = self.kana_start[i] + self.kana_at[b] - self.kana_at[w0]
            c0 = t0
            if context[k]:
                size = mix.max_context if u[k, 4] < 0.5 else 1 + int((u[k, 4] - 0.5) * 2 * mix.max_context)
                c0 = max(self.run[i], t0 - size)
            sources.append(np.concatenate([head, self.text[c0:t0], mid, self.kana[k0:k1]]))
            targets.append(self.text[t0:t1])
        return sources, targets


def from_group(name, group, held_out=False) -> Sentences:
    """One row group of a reading file; with held_out, only the documents kept for measuring."""
    file = pq.ParquetFile(cache("readings", "fineweb2") / f"{name}.parquet")
    t = file.read_row_group(group, columns=COLUMNS, use_threads=False)
    first = sum(file.metadata.row_group(g).num_rows for g in range(group))
    held = np.load(cache("split", "fineweb2") / f"{name}.heldout.npy")[first:first + t.num_rows]
    col = {c: pc.list_flatten(t.column(c).combine_chunks()) for c in COLUMNS}
    doc = pc.list_parent_indices(t.column("sentences").combine_chunks()).to_numpy()
    usable = col["target"].to_numpy(zero_copy_only=False) & (held[doc] == held_out)
    sizes = pc.fill_null(pc.list_value_length(col["wt"]), 0).to_numpy()
    return Sentences(col["sentences"].to_pylist(), col["readings"].to_pylist(), usable, doc,
                     pc.list_flatten(col["wt"]).to_numpy(), pc.list_flatten(col["wr"]).to_numpy(),
                     np.concatenate([[0], np.cumsum(sizes)]))


@functools.cache
def supervised(name) -> Sentences:
    """The Tatoeba training sentences or Claude's, each a document of its own."""
    t = pq.read_table(cache("readings") / f"{name}.parquet").combine_chunks()
    wt, wr = (t.column(c).combine_chunks() for c in ("wt", "wr"))
    n = t.num_rows
    return Sentences(t.column("sentence").to_pylist(), t.column("reading").to_pylist(), np.ones(n, bool),
                     np.arange(n), pc.list_flatten(wt).to_numpy(), pc.list_flatten(wr).to_numpy(),
                     np.concatenate([[0], np.cumsum(pc.list_value_length(wt).to_numpy())]))


@functools.cache
def all_groups() -> list:
    folder = cache("readings", "fineweb2")
    return [(p.stem, g) for p in sorted(folder.glob("*.parquet"))
            for g in range(pq.ParquetFile(p).metadata.num_row_groups)]


class Examples:
    """Many examples in flat arrays: source i is src[src_off[i]:src_off[i + 1]], and so on."""

    def __init__(self, sources, targets):
        self.src_off = np.concatenate([[0], np.cumsum([len(s) for s in sources])]).astype(np.int64)
        self.tgt_off = np.concatenate([[0], np.cumsum([len(s) for s in targets])]).astype(np.int64)
        self.src = np.concatenate(sources)
        self.tgt = np.concatenate(targets)

    def __len__(self):
        return len(self.src_off) - 1

    def pair(self, i):
        return self.src[self.src_off[i]:self.src_off[i + 1]], self.tgt[self.tgt_off[i]:self.tgt_off[i + 1]]


def chunk(seed, number, mix: Mix) -> Examples:
    """Chunk `number` of the endless training stream."""
    groups = all_groups()
    epoch, at = divmod(number * CHUNK_GROUPS, len(groups))
    order = np.random.default_rng([seed, 1, epoch]).permutation(len(groups))
    rng = np.random.default_rng([seed, 2, number])
    sources, targets = [], []
    for g in order[at:at + CHUNK_GROUPS]:
        part = from_group(*groups[g])
        s, t = part.examples(part.usable, rng, mix)
        sources += s
        targets += t
    if mix.supervised_share:
        extra = round(len(sources) * mix.supervised_share / (1 - mix.supervised_share))
        claude = round(extra * mix.claude_share)
        for name, n in (("claude_sentences", claude), ("tatoeba_train", extra - claude)):
            pool = supervised(name)
            s, t = pool.examples(rng.choice(pool.usable, n), rng, mix)
            sources += s
            targets += t
    return Examples(sources, targets)


def batches(examples: Examples, seed, number, batch_tokens, joined, window=65536) -> list:
    """Example numbers grouped into batches of similar length, at most batch_tokens tokens with
    padding, in a fixed shuffled order. `joined`: source and target make one sequence (the
    prefix model); otherwise each is padded on its own (the encoder-decoder)."""
    rng = np.random.default_rng([seed, 3, number])
    order = rng.permutation(len(examples))
    s_len, t_len = np.diff(examples.src_off), np.diff(examples.tgt_off) + 1
    if joined:
        s_len, t_len = s_len + t_len, np.zeros_like(t_len)
    out = []
    for w in range(0, len(order), window):
        part = order[w:w + window]
        part = part[np.lexsort((t_len[part], s_len[part] if joined else s_len[part] // 8))]
        group, longest_s, longest_t, made = [], 0, 0, []
        for i in part:
            ls, lt = max(longest_s, padded(s_len[i])), max(longest_t, padded(t_len[i]))
            if group and (ls + lt) * (len(group) + 1) > batch_tokens:
                made.append(np.array(group))
                group, ls, lt = [], padded(s_len[i]), padded(t_len[i])
            group.append(i)
            longest_s, longest_t = ls, lt
        if len(group) > 32:  # a smaller leftover is dropped
            made.append(np.array(group))
        out += [made[j] for j in rng.permutation(len(made))]
    return out


def padded(n, step=8):
    return (int(n) + step - 1) // step * step


def collate(pairs):
    """For the encoder-decoder: (source, decoder input, wanted output), padded. The decoder is
    given <out> and the text, and is to write the text and <eos>."""
    src = np.full((len(pairs), padded(max(len(s) for s, _ in pairs))), vocab.PAD, np.int64)
    inp = np.full((len(pairs), padded(max(len(t) for _, t in pairs) + 1)), vocab.PAD, np.int64)
    out = inp.copy()
    for j, (s, t) in enumerate(pairs):
        src[j, :len(s)] = s
        inp[j, 0] = vocab.OUT
        inp[j, 1:len(t) + 1] = t
        out[j, :len(t)] = t
        out[j, len(t)] = vocab.EOS
    return src, inp, out


def collate_joined(pairs):
    """For the prefix model: (source, <out> and the text in one sequence, the length of each
    source, wanted output, with padding wherever nothing is to be written)."""
    seq = np.full((len(pairs), padded(max(len(s) + len(t) for s, t in pairs) + 1)), vocab.PAD, np.int64)
    out = seq.copy()
    prefix = np.array([len(s) for s, _ in pairs], np.int64)
    for j, (s, t) in enumerate(pairs):
        n = len(s)
        seq[j, :n] = s
        seq[j, n] = vocab.OUT
        seq[j, n + 1:n + 1 + len(t)] = t
        out[j, n:n + len(t)] = t
        out[j, n + len(t)] = vocab.EOS
    return seq, prefix, out
