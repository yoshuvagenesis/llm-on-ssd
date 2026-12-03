"""The .moe pack format shared by convert.py (writer), ref_pack.py (reader) and the
Rust engine (src/pack.rs). Keep the three in sync.

File layout
  [0..8)    magic b"MOEPACK1"
  [8..16)   u64 header length (bytes)
  [16..24)  u64 data start (multiple of 4096)
  [24..)    header: UTF-8 text, one record per line
  [data start..) data; every offset below is relative to data start

Header records
  cfg <key> <value>
  t <name> <fmt> <rows> <cols> <offset> <nbytes>      fmt: f32 | bf16 | q8 | q4 | q4b
  e <layer> <expert> <offset> <nbytes>                one expert, 4096-aligned
  vocab <offset> <nbytes>

Tensor formats (row-major, `cols` divisible by 32)
  f32  : rows*cols float32
  bf16 : rows*cols bfloat16 (raw bits)
  q8   : int8 values [rows*cols], then float32 scales [rows*(cols/32)]
         value = q * scale
  q4   : 4-bit values [rows*cols/2], then float32 scales [rows*(cols/32)]
         per row, per 32-block: byte j (0..16) = (q[j] + 8) | (q[j+16] + 8) << 4
         value = q * scale, q in -8..7
  q4b  : like q4, but the scales are bfloat16 (2 bytes): 4.5 bits per weight
Expert block: gate [F x H], up [F x H], down [H x F] in the format given by
  `cfg expert_fmt` (q4 if absent, or q4b), back to back, padded to a multiple of 4096.
Vocab blob: for each token id: u32 byte length, then the token's raw bytes.
"""
import struct

import numpy as np

MAGIC = b"MOEPACK1"
ALIGN = 4096
QK = 32


def round_up(n, a=ALIGN):
    return (n + a - 1) // a * a


def nbytes(fmt, rows, cols):
    nb = cols // QK
    return {
        "f32": rows * cols * 4,
        "bf16": rows * cols * 2,
        "q8": rows * cols + rows * nb * 4,
        "q4": rows * cols // 2 + rows * nb * 4,
        "q4b": rows * cols // 2 + rows * nb * 2,
    }[fmt]


def expert_nbytes(H, F, fmt="q4"):
    return round_up(2 * nbytes(fmt, F, H) + nbytes(fmt, H, F))


def to_bf16_bits(x):
    bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def bf16_to_f32(u):
    return (u.astype(np.uint32) << 16).view(np.float32)


# ---------------------------------------------------------------- quantizers

def quant_q8(w):
    rows, cols = w.shape
    b = w.reshape(rows, cols // QK, QK).astype(np.float32)
    amax = np.abs(b).max(-1)
    d = (amax / 127.0).astype(np.float32)
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1), 0.0).astype(np.float32)
    q = np.clip(np.rint(b * inv[..., None]), -127, 127).astype(np.int8)
    return q.reshape(rows, cols), d


# How quant_q4 picks each block's scale. "absmax" is the original rule (the value with the
# largest magnitude maps to -8). "search" (the default) tries a few smaller scales too and
# keeps, per block, whichever rounds the block with the least squared error, so it is never
# worse than absmax. On real Qwen3.6 weights it lowers the weight error by about 4%, and
# encoding takes about 3 times longer. The pack format is the same either way; convert.py
# sets this from --quant. Six multipliers: 4 gave 3.8%, 8 gave 4.3% (diminishing returns).
#
# Two more rules use real activations (see calib/ and quant_proxy.py): "weighted" is "search" with each input channel's
# error weighted by how large its activations are, and "gptq" additionally corrects the weights that are still to be
# rounded for the error already made (GPTQ; it needs the input covariance matrix of the layer). Tensors without
# statistics fall back to "search".
Q4_METHOD = "search"
SEARCH_MULTS = (0.96, 0.92, 0.88, 0.84, 0.80, 0.76)


def _round_scale(d, bf16_scales):
    return bf16_to_f32(to_bf16_bits(d)) if bf16_scales else d.astype(np.float32)


def _quantize_with(b, d):
    """int values in -8..7 for blocks b [n, 32] at scales d [n] (0 where d == 0)."""
    inv = np.where(d != 0, 1.0 / np.where(d != 0, d, 1), 0.0).astype(np.float32)
    return np.clip(np.rint(b * inv[:, None]), -8, 7).astype(np.int8)


def quant_q4(w, bf16_scales=False, method=None, importance=None):
    """Q4_0-style 4-bit blocks of 32 values. Returns (q in -8..7 [rows, cols], scales [rows, blocks]).

    absmax: the value with the largest magnitude maps to -8, so the full range is used.
    search: also tries smaller scales (so the largest values may clip but the rest are
    rounded more finely), refits each candidate's scale by least squares, and keeps the
    candidate with the smallest squared error per block, including the absmax result
    itself, so no block gets worse. With bf16_scales the stored scale is the bf16-rounded
    one, and the error is measured with it.
    """
    method = method or Q4_METHOD
    if importance is not None and method in ("search", "weighted", "gptq"):
        return _quant_q4_weighted(w, bf16_scales, importance)
    if method in ("weighted", "gptq"):
        method = "search"  # no statistics for this tensor
    rows, cols = w.shape
    b = w.reshape(rows, cols // QK, QK).astype(np.float32)
    idx = np.abs(b).argmax(-1)
    mx = np.take_along_axis(b, idx[..., None], -1)[..., 0]
    d = (mx / -8.0).astype(np.float32)
    if bf16_scales:
        d = bf16_to_f32(to_bf16_bits(d))
    inv = np.where(d != 0, 1.0 / np.where(d != 0, d, 1), 0.0).astype(np.float32)
    q = np.clip(np.rint(b * inv[..., None]), -8, 7).astype(np.int8)
    if method == "absmax":
        return q.reshape(rows, cols), d
    if method != "search":
        raise ValueError(f"unknown q4 method {method}")

    bf = b.reshape(-1, QK)
    d0 = d.reshape(-1)
    best_q = q.reshape(-1, QK)
    best_d = d0.copy()
    b2 = (bf * bf).sum(1)

    def sq_err(qq, dd):
        qf = qq.astype(np.float32)
        return b2 - 2 * dd * np.einsum("ij,ij->i", bf, qf) + dd * dd * np.einsum("ij,ij->i", qf, qf)

    best_e = sq_err(best_q, best_d)
    for m in SEARCH_MULTS:
        dc = _round_scale(d0 * np.float32(m), bf16_scales)
        qc = _quantize_with(bf, dc)
        qf = qc.astype(np.float32)
        num, den = np.einsum("ij,ij->i", bf, qf), np.einsum("ij,ij->i", qf, qf)
        ok = den > 0
        fit = _round_scale(np.where(ok, num / np.where(ok, den, 1), 0.0).astype(np.float32), bf16_scales)
        e = b2 - 2 * fit * num + fit * fit * den
        better = ok & (e < best_e)
        if better.any():
            best_q = np.where(better[:, None], qc, best_q)
            best_d = np.where(better, fit, best_d)
            best_e = np.where(better, e, best_e)
    return best_q.reshape(rows, cols), best_d.reshape(rows, cols // QK)


def _quant_q4_weighted(w, bf16_scales, h):
    """The "search" rule with a per-input-channel weight h [cols] in the error: sum_j h_j (w_j - q_j d)^2 per block, so the
    channels that carry large activations are rounded more carefully. Keeps the absmax result as a candidate (never worse
    in this weighted error)."""
    rows, cols = w.shape
    ncb = cols // QK
    b = w.reshape(rows, ncb, QK).astype(np.float32)
    hb = np.asarray(h, dtype=np.float32).reshape(ncb, QK)
    hb = hb / max(float(hb.mean()), 1e-30)
    idx = np.abs(b).argmax(-1)
    mx = np.take_along_axis(b, idx[..., None], -1)[..., 0]
    d0 = (mx / -8.0).astype(np.float32)
    if bf16_scales:
        d0 = bf16_to_f32(to_bf16_bits(d0))
    hw = b * hb[None]  # h * w, reused below

    def q_of(d):
        inv = np.where(d != 0, 1.0 / np.where(d != 0, d, 1), 0.0).astype(np.float32)
        return np.clip(np.rint(b * inv[..., None]), -8, 7).astype(np.int8)

    b2 = (hw * b).sum(-1)

    def werr(q, d):
        qf = q.astype(np.float32)
        return b2 - 2 * d * (hw * qf).sum(-1) + d * d * (hb[None] * qf * qf).sum(-1)

    best_q = q_of(d0)
    best_d = d0.copy()
    best_e = werr(best_q, best_d)
    for m in SEARCH_MULTS:
        dc = _round_scale(d0 * np.float32(m), bf16_scales)
        qc = q_of(dc)
        qf = qc.astype(np.float32)
        num, den = (hw * qf).sum(-1), (hb[None] * qf * qf).sum(-1)
        ok = den > 0
        fit = _round_scale(np.where(ok, num / np.where(ok, den, 1), 0.0).astype(np.float32), bf16_scales)
        e = b2 - 2 * fit * num + fit * fit * den
        better = ok & (e < best_e)
        if better.any():
            best_q = np.where(better[..., None], qc, best_q)
            best_d = np.where(better, fit, best_d)
            best_e = np.where(better, e, best_e)
    return best_q.reshape(rows, cols), best_d


def dead_channel_weight(h):
    """Importance given to input channels that were exactly silent on the calibration inputs (h == 0): a small fraction of the
    others' mean, so their weights still take part in the scale search (a big weight in a silent channel is not clipped for free)
    without outweighing anything that was seen to matter. Used by both the weighted search and GPTQ."""
    dead = np.asarray(h) == 0
    return max(1e-3 * float(np.asarray(h)[~dead].mean()), 1e-12) if (~dead).any() else 1.0


def quant_q4_gptq(w, H, bf16_scales=False, damp=0.01, block=128, row_chunk=1024):
    """GPTQ for the 4-bit block format. w [rows, cols] weights, H [cols, cols] = mean of x x^T over calibration inputs x.
    Columns are rounded left to right in their natural order (so every block of 32 stays aligned with the pack's blocks);
    after each column the rounding error is spread over the columns still to come, weighted by the inverse covariance, so
    the layer's OUTPUT on real inputs stays close to the original. The scale of each (row, block of 32) is chosen when its
    first column is reached, from the weights as corrected so far, with the weighted search rule. Returns the same
    (q, scales) as quant_q4, so the pack format is unchanged. Rows are independent, so they are done in chunks that fit the
    CPU cache (much faster than one big array)."""
    rows, cols = w.shape
    H = np.array(H, dtype=np.float64)
    h = np.diag(H).copy()
    dead = h == 0  # input channels that were exactly silent on every calibration input
    H[dead, dead] = 1.0
    H[np.arange(cols), np.arange(cols)] += damp * float(np.mean(np.diag(H)))
    U = np.linalg.cholesky(np.linalg.inv(H)).T.astype(np.float32)  # upper factor of the inverse covariance
    hq = np.maximum(h, 1e-12).astype(np.float32)
    if dead.any():
        # A channel that was silent on the calibration text is not silent on every text (a rare token, another language, code):
        # its weights are kept and rounded like the others, only without error correction (its row and column of H are zero, so
        # nothing is spread to or from it). It gets a small weight in the scale search so that a large weight in it does not
        # fall outside the block's scale; blocks without a dead channel are unaffected, byte for byte.
        hq[dead] = dead_channel_weight(h)
    Q = np.zeros((rows, cols), np.int8)
    D = np.zeros((rows, cols // QK), np.float32)
    for r0 in range(0, rows, row_chunk):
        r1 = min(rows, r0 + row_chunk)
        W = np.array(w[r0:r1], dtype=np.float32)
        for i1 in range(0, cols, block):
            i2 = min(i1 + block, cols)
            W1 = W[:, i1:i2].copy()
            E1 = np.zeros_like(W1)
            U1 = U[i1:i2, i1:i2]
            for j in range(i2 - i1):
                col = i1 + j
                if col % QK == 0:
                    _, dg = _quant_q4_weighted(W1[:, j:j + QK], bf16_scales, hq[col:col + QK])
                    scale = dg[:, 0]
                    inv = np.where(scale != 0, np.float32(1.0) / np.where(scale != 0, scale, 1), 0).astype(np.float32)
                    D[r0:r1, col // QK] = scale
                wc = W1[:, j]
                q = np.clip(np.rint(wc * inv), -8, 7)
                Q[r0:r1, col] = q
                err = (wc - q * scale) / U1[j, j]
                W1[:, j:] -= np.outer(err, U1[j, j:])
                E1[:, j] = err
            W[:, i2:] -= E1 @ U[i1:i2, i2:]
    return Q, D


def pack_q4(q):
    rows, cols = q.shape
    u = (q.astype(np.int16) + 8).astype(np.uint8).reshape(rows, cols // QK, QK)
    packed = (u[..., :16] & 0x0F) | (u[..., 16:] << 4)
    return packed.reshape(rows, cols // 2)


def unpack_q4(packed, rows, cols):
    p = packed.reshape(rows, cols // QK, 16)
    lo = (p & 0x0F).astype(np.int8) - 8
    hi = (p >> 4).astype(np.int8) - 8
    return np.concatenate([lo, hi], axis=-1).reshape(rows, cols)


def encode(fmt, w, stats=None):
    """float32 [rows, cols] -> bytes in pack format. stats (optional, for 4-bit formats with the "weighted" or "gptq"
    rule): {"diag": mean of x^2 per input channel, "H": mean of x x^T}."""
    if fmt == "f32":
        return np.ascontiguousarray(w, dtype=np.float32).tobytes()
    if fmt == "bf16":
        return to_bf16_bits(w).tobytes()
    if fmt == "q8":
        q, d = quant_q8(w)
        return q.tobytes() + d.astype(np.float32).tobytes()
    if fmt in ("q4", "q4b"):
        bf = fmt == "q4b"
        if stats is not None and Q4_METHOD == "gptq" and stats.get("H") is not None:
            q, d = quant_q4_gptq(w, stats["H"], bf16_scales=bf)
        elif stats is not None and Q4_METHOD in ("weighted", "gptq") and stats.get("diag") is not None:
            imp = np.array(stats["diag"], dtype=np.float64)
            if (imp == 0).any():
                imp[imp == 0] = dead_channel_weight(imp)
            q, d = quant_q4(w, bf16_scales=bf, method="weighted", importance=imp)
        else:
            q, d = quant_q4(w, bf16_scales=bf)
        return pack_q4(q).tobytes() + (to_bf16_bits(d).tobytes() if bf else d.astype(np.float32).tobytes())
    raise ValueError(fmt)


def encode_large(fmt, w, rows_per=16384):
    """encode() in chunks of rows (same bytes), so huge matrices such as a 248k-row output
    head do not need several full-size temporary copies in RAM."""
    rows = w.shape[0]
    if fmt in ("f32", "bf16") or rows <= rows_per:
        return encode(fmt, w)
    vals, scales = [], []
    for r0 in range(0, rows, rows_per):
        chunk = w[r0:r0 + rows_per]
        part = encode(fmt, chunk)
        nv = chunk.shape[0] * chunk.shape[1] // (1 if fmt == "q8" else 2)  # values come before scales
        vals.append(part[:nv])
        scales.append(part[nv:])
    return b"".join(vals) + b"".join(scales)


def decode(fmt, buf, rows, cols):
    """bytes -> dequantized float32 [rows, cols] (used by the reference)."""
    nb = cols // QK
    if fmt == "f32":
        return np.frombuffer(buf, np.float32, rows * cols).reshape(rows, cols).copy()
    if fmt == "bf16":
        u = np.frombuffer(buf, np.uint16, rows * cols).astype(np.uint32) << 16
        return u.view(np.float32).reshape(rows, cols)
    if fmt == "q8":
        q = np.frombuffer(buf, np.int8, rows * cols).reshape(rows, cols).astype(np.float32)
        d = np.frombuffer(buf, np.float32, rows * nb, offset=rows * cols).reshape(rows, nb)
        return (q.reshape(rows, nb, QK) * d[..., None]).reshape(rows, cols)
    if fmt in ("q4", "q4b"):
        n = rows * cols // 2
        q = unpack_q4(np.frombuffer(buf, np.uint8, n), rows, cols).astype(np.float32)
        if fmt == "q4":
            d = np.frombuffer(buf, np.float32, rows * nb, offset=n).reshape(rows, nb)
        else:
            d = bf16_to_f32(np.frombuffer(buf, np.uint16, rows * nb, offset=n)).reshape(rows, nb)
        return (q.reshape(rows, nb, QK) * d[..., None]).reshape(rows, cols)
    raise ValueError(fmt)


# ---------------------------------------------------------------- reader

class Pack:
    def __init__(self, path):
        self.f = open(path, "rb")
        if self.f.read(8) != MAGIC:
            raise ValueError("not a .moe pack")
        hlen, self.data_start = struct.unpack("<QQ", self.f.read(16))
        self.cfg, self.tensors, self.experts, self.vocab = {}, {}, {}, None
        for line in self.f.read(hlen).decode().splitlines():
            p = line.split()
            if not p:
                continue
            if p[0] == "cfg":
                self.cfg[p[1]] = p[2]
            elif p[0] == "t":
                self.tensors[p[1]] = (p[2], int(p[3]), int(p[4]), int(p[5]), int(p[6]))
            elif p[0] == "e":
                self.experts[(int(p[1]), int(p[2]))] = (int(p[3]), int(p[4]))
            elif p[0] == "vocab":
                self.vocab = (int(p[1]), int(p[2]))

    def ci(self, k):
        return int(self.cfg[k])

    def cf(self, k):
        return float(self.cfg[k])

    def raw(self, off, n):
        self.f.seek(self.data_start + off)
        return self.f.read(n)

    def tensor(self, name):
        fmt, rows, cols, off, n = self.tensors[name]
        return decode(fmt, self.raw(off, n), rows, cols)

    def expert(self, l, e):
        H, F = self.ci("hidden_size"), self.ci("moe_intermediate_size")
        fmt = self.cfg.get("expert_fmt", "q4")
        off, _ = self.experts[(l, e)]
        a, b = nbytes(fmt, F, H), nbytes(fmt, H, F)
        buf = self.raw(off, 2 * a + b)
        return decode(fmt, buf[:a], F, H), decode(fmt, buf[a:2 * a], F, H), decode(fmt, buf[2 * a:], H, F)

    def tokens(self):
        off, n = self.vocab
        blob, out, i = self.raw(off, n), [], 0
        while i < len(blob):
            (ln,) = struct.unpack_from("<I", blob, i)
            out.append(blob[i + 4:i + 4 + ln])
            i += 4 + ln
        return out
