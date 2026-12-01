#!/usr/bin/env python3
"""qrnet: train a character-level language model that fits in one QR code.

    uv run train.py                          train on the system dictionary, write model.bin / model.png / model.svg
    uv run train.py --words names.txt --out build   train on your own word list (one word per line)
    uv run train.py --exp NAME               train one experiment from EXPERIMENTS, write runs/NAME.json
    uv run train.py --sweep                  train every experiment (parallel) and print the results table

Everything is quantisation-aware: the loss that is reported for a quantised model is
measured on exactly the integers that get packed into the QR code.
"""
import argparse, json, math, os, shutil, struct, subprocess, sys, time, zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
WORDS = os.environ.get("QRNET_WORDS", "/usr/share/dict/words")
QR_BYTES = 2953            # byte-mode capacity of a version 40-L QR code
HEADER = 16
AZ = "abcdefghijklmnopqrstuvwxyz"
ALPHABET = AZ              # token 0 is start/end, token i is ALPHABET[i - 1]
VOCAB = 27
CTX = 13                   # start token + the longest word (12 letters)
SEED = 1337
MAGIC = b"QN"
FORMAT = 1
ARCH_GRU = 1               # the shipped format only knows the GRU


def configure(alphabet, longest):
    """Set the vocabulary and context for a word list. The defaults are a-z and 12 letters."""
    global ALPHABET, VOCAB, CTX
    if len(alphabet) > 60 or len(alphabet_bytes(alphabet)) > 255:
        sys.exit(f"the word list uses {len(alphabet)} different characters; qrnet supports at most 60")
    if longest > 31:
        sys.exit("words longer than 31 characters are not supported; lower --max-len")
    ALPHABET, VOCAB, CTX = alphabet, len(alphabet) + 1, longest + 1


def alphabet_bytes(alphabet):
    """a-z is implied by an empty alphabet field; anything else is stored as UTF-8 in the payload."""
    return b"" if alphabet == AZ else alphabet.encode("utf-8")


# ---------------------------------------------------------------- data

def load_words(path=None, min_len=3, max_len=12):
    """Lower-cased, letters-only words of length min_len..max_len, deduplicated, fixed 90/10 split."""
    seen = set()
    for line in open(path or WORDS, encoding="utf-8", errors="ignore"):
        w = line.strip().lower()
        if min_len <= len(w) <= max_len and w.isalpha():
            seen.add(w)
    words = sorted(seen)
    rng = np.random.RandomState(SEED)
    rng.shuffle(words)
    n_val = len(words) // 10
    return words[n_val:], words[:n_val]


def encode(words):
    x = torch.zeros(len(words), CTX, dtype=torch.long)
    y = torch.full((len(words), CTX), -1, dtype=torch.long)
    for i, w in enumerate(words):
        t = [ALPHABET.index(c) + 1 for c in w]
        x[i, 1:len(t) + 1] = torch.tensor(t)
        y[i, :len(t)] = torch.tensor(t)
        y[i, len(t)] = 0
    return x, y


# ---------------------------------------------------------------- quantised weights

def qrange(bits):
    """Integer range of a weight. bits=0 means ternary {-1,0,1} (packed 5 per byte)."""
    if bits == 0:
        return 1, 1
    return 2 ** (bits - 1), 2 ** (bits - 1) - 1


def bits_per_weight(bits):
    return 1.6 if bits == 0 else bits


class QW(nn.Module):
    """A weight tensor with a learned step size (LSQ) and a straight-through estimator."""

    def __init__(self, *shape, bits, std):
        super().__init__()
        self.w = nn.Parameter(torch.randn(*shape) * std)
        self.step = nn.Parameter(torch.tensor(1.0))
        self.bits = bits
        self.on = False

    def start_quant(self):
        if self.bits is None:
            return
        qn, qp = qrange(self.bits)
        self.step.data = 2 * self.w.detach().abs().mean() / math.sqrt(max(qp, 1))
        self.on = True

    def ints(self):
        qn, qp = qrange(self.bits)
        s = self.step.detach().float()
        return torch.round(torch.clamp(self.w.detach() / s, -qn, qp)).to(torch.int64)

    def forward(self):
        if not self.on:
            return self.w
        qn, qp = qrange(self.bits)
        g = 1.0 / math.sqrt(self.w.numel() * max(qp, 1))
        s = self.step * g + (self.step - self.step * g).detach()
        x = torch.clamp(self.w / s, -qn, qp)
        x = x + (torch.round(x) - x).detach()
        return x * s


def rms(x):
    return x / torch.sqrt((x * x).mean(-1, keepdim=True) + 1e-6)


class Base(nn.Module):
    def tensors(self):
        """Quantised tensors in pack order."""
        return [m for m in self.modules() if isinstance(m, QW)]

    def n_params(self):
        return sum(t.w.numel() for t in self.tensors())

    def start_quant(self):
        for t in self.tensors():
            t.start_quant()

    def payload_bytes(self, bits):
        n = self.n_params()
        body = math.ceil(n / 5) if bits == 0 else math.ceil(n * bits / 8)
        return HEADER + len(alphabet_bytes(ALPHABET)) + 4 * (len(self.tensors()) + self.n_extra) + body

    n_extra = 0  # extra float32 scalars stored after the per-tensor steps


# ---------------------------------------------------------------- models

class Transformer(Base):
    """Decoder-only transformer: tied embeddings, no biases, parameter-free RMS norm, ReLU MLP."""
    n_extra = 1

    def __init__(self, d, layers, heads, mlp, bits):
        super().__init__()
        self.d, self.layers, self.heads, self.mlp = d, layers, heads, mlp
        q = lambda *s, std: QW(*s, bits=bits, std=std)
        self.emb = q(VOCAB, d, std=0.3)
        self.pos = q(CTX, d, std=0.3)
        self.blocks = nn.ModuleList()
        for _ in range(layers):
            self.blocks.append(nn.ModuleList([
                q(d, d, std=d ** -0.5), q(d, d, std=d ** -0.5), q(d, d, std=d ** -0.5),
                q(d, d, std=0.5 * d ** -0.5),
                q(mlp, d, std=d ** -0.5), q(d, mlp, std=0.5 * mlp ** -0.5)]))
        self.out_scale = nn.Parameter(torch.tensor(1.0))
        self.register_buffer("mask", torch.tril(torch.ones(CTX, CTX)) == 0)

    def forward(self, idx):
        B, T = idx.shape
        H, dh = self.heads, self.d // self.heads
        E = self.emb()
        x = E[idx] + self.pos()[:T]
        for wq, wk, wv, wo, w1, w2 in self.blocks:
            h = rms(x)
            sp = lambda w: (h @ w().T).view(B, T, H, dh).transpose(1, 2)
            att = sp(wq) @ sp(wk).transpose(-1, -2) / math.sqrt(dh)
            att = att.masked_fill(self.mask[:T, :T], float("-inf")).softmax(-1)
            y = (att @ sp(wv)).transpose(1, 2).reshape(B, T, self.d)
            x = x + y @ wo().T
            x = x + torch.relu(rms(x) @ w1().T) @ w2().T
        return self.out_scale * (rms(x) @ E.T)


class GRU(Base):
    """Baseline: one GRU layer, hidden size = embedding size, tied output embedding, no biases."""
    n_extra = 1

    def __init__(self, d, bits):
        super().__init__()
        self.d = d
        self.emb = QW(VOCAB, d, bits=bits, std=0.3)
        self.wi = QW(3 * d, d, bits=bits, std=d ** -0.5)
        self.wh = QW(3 * d, d, bits=bits, std=d ** -0.5)
        self.out_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, idx):
        B, T = idx.shape
        E, wi, wh, d = self.emb(), self.wi(), self.wh(), self.d
        h = torch.zeros(B, d)
        out = []
        for t in range(T):
            gi, gh = E[idx[:, t]] @ wi.T, h @ wh.T
            r = torch.sigmoid(gi[:, :d] + gh[:, :d])
            z = torch.sigmoid(gi[:, d:2 * d] + gh[:, d:2 * d])
            n = torch.tanh(gi[:, 2 * d:] + r * gh[:, 2 * d:])
            h = (1 - z) * n + z * h
            out.append(h)
        return self.out_scale * (rms(torch.stack(out, 1)) @ E.T)


class MLP(Base):
    """Baseline: fixed window of the last k characters -> concatenated embeddings -> ReLU -> logits."""

    def __init__(self, k, e, hidden, bits):
        super().__init__()
        self.k = k
        self.emb = QW(VOCAB, e, bits=bits, std=0.5)
        self.w1 = QW(hidden, k * e, bits=bits, std=(k * e) ** -0.5)
        self.w2 = QW(VOCAB, hidden, bits=bits, std=hidden ** -0.5)

    def forward(self, idx):
        B, T = idx.shape
        E = self.emb()
        pad = torch.cat([torch.zeros(B, self.k - 1, dtype=torch.long), idx], 1)
        win = torch.stack([pad[:, i:i + T] for i in range(self.k)], 2)  # B,T,k
        return torch.relu(E[win].reshape(B, T, -1) @ self.w1().T) @ self.w2().T


class NGram(Base):
    """Baseline: a table of logits indexed by the previous n-1 characters."""

    def __init__(self, n, bits):
        super().__init__()
        self.n = n
        self.table = QW(VOCAB ** (n - 1), VOCAB, bits=bits, std=0.1)

    def forward(self, idx):
        B, T = idx.shape
        pad = torch.cat([torch.zeros(B, self.n - 2, dtype=torch.long), idx], 1)
        key = torch.zeros(B, T, dtype=torch.long)
        for i in range(self.n - 1):
            key = key * VOCAB + pad[:, i:i + T]
        return self.table()[key]


def fit_gru(bits):
    """Largest hidden size whose packed payload fits in one QR code, for the current vocabulary."""
    d = 2
    while GRU(d + 1, bits).payload_bytes(bits) <= QR_BYTES and d < 255:
        d += 1
    return dict(kind="gru", bits=bits, d=d)


def build(cfg):
    kind, bits = cfg["kind"], cfg["bits"]
    if kind == "transformer":
        return Transformer(cfg["d"], cfg["layers"], cfg.get("heads", 2), cfg["mlp"], bits)
    if kind == "gru":
        return GRU(cfg["d"], bits)
    if kind == "mlp":
        return MLP(cfg["k"], cfg["e"], cfg["hidden"], bits)
    if kind == "ngram":
        return NGram(cfg["n"], bits)
    raise ValueError(kind)


def tf(bits, layers, d, mlp=None, heads=2, **kw):
    return dict(kind="transformer", bits=bits, layers=layers, d=d, mlp=mlp or 2 * d, heads=heads, **kw)


# Every configuration below was sized by hand to fill, but not exceed, 2953 bytes
# (train.py refuses to run one that does not fit). bits=0 is ternary, bits=None is float32.
# The transformer, MLP and n-gram models exist only for this comparison: the QR format stores the GRU.
EXPERIMENTS = {
    # quantisation sweep, one layer
    "tf1-8bit":    tf(8, 1, 16, 38),
    "tf1-6bit":    tf(6, 1, 20, 36),
    "tf1-5bit":    tf(5, 1, 22, 41),
    "tf1-4bit":    tf(4, 1, 24, 52),
    "tf1-3bit":    tf(3, 1, 28, 62),
    "tf1-2bit":    tf(2, 1, 36, 69),
    "tf1-ternary": tf(0, 1, 40, 81),
    # other shapes of the one-layer, 4-bit transformer
    "tf1-4bit-wide-mlp": tf(4, 1, 20, 85),
    "tf1-4bit-wide-d":   tf(4, 1, 26, 39),
    "tf1-4bit-1head":    tf(4, 1, 24, 52, heads=1),
    "tf1-4bit-4heads":   tf(4, 1, 24, 52, heads=4),
    # same sweep, two layers
    "tf2-5bit":    tf(5, 2, 14, 44),
    "tf2-4bit":    tf(4, 2, 16, 47),
    "tf2-3bit":    tf(3, 2, 20, 45),
    "tf2-2bit":    tf(2, 2, 24, 61),
    "tf2-ternary": tf(0, 2, 28, 62),
    # baselines in the same byte budget
    "bigram-f32":   dict(kind="ngram", n=2, bits=None),
    "bigram-8bit":  dict(kind="ngram", n=2, bits=8),
    "trigram-1bit": dict(kind="ngram", n=3, bits=1),
    "trigram-f32":  dict(kind="ngram", n=3, bits=None, over_budget=True),
    "tf1-f32":      tf(None, 1, 24, 52, over_budget=True),   # tf1-4bit without quantisation
    "mlp-4bit":     dict(kind="mlp", bits=4, k=4, e=8, hidden=95),
    "mlp-3bit":     dict(kind="mlp", bits=3, k=4, e=10, hidden=112),
    "gru-6bit":     dict(kind="gru", bits=6, d=23),
    "gru-5bit":     dict(kind="gru", bits=5, d=25),
    "gru-4bit":     dict(kind="gru", bits=4, d=29),
    "gru-3bit":     dict(kind="gru", bits=3, d=33),
    "gru-2bit":     dict(kind="gru", bits=2, d=41),
    "gru-ternary":  dict(kind="gru", bits=0, d=47),
    "gru-f32":      dict(kind="gru", bits=None, d=29, over_budget=True),   # the shipped model without quantisation
}
SHIP_BITS = 4   # the shipped model is fit_gru(SHIP_BITS); for a-z that is exactly "gru-4bit"


# ---------------------------------------------------------------- training

@torch.no_grad()
def evaluate(model, x, y):
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(x), 4096):
        logits = model(x[i:i + 4096])
        tot += F.cross_entropy(logits.reshape(-1, VOCAB), y[i:i + 4096].reshape(-1),
                               ignore_index=-1, reduction="sum").item()
        n += (y[i:i + 4096] >= 0).sum().item()
    model.train()
    return tot / n


def train(cfg, steps=30000, batch=256, lr=4e-3, log=print, seed=SEED, data=None):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    train_w, val_w = data or load_words()
    xt, yt = encode(train_w)
    xv, yv = encode(val_w)
    model = build(cfg)
    bits = cfg["bits"]
    if bits is not None and not cfg.get("over_budget"):
        assert model.payload_bytes(bits) <= QR_BYTES, f"does not fit: {model.payload_bytes(bits)} bytes"
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0, betas=(0.9, 0.98))
    warm_float = int(0.25 * steps)          # float warm-up, then quantisation switches on
    g = torch.Generator().manual_seed(seed)
    t0 = time.time()
    for step in range(steps):
        if step == warm_float and bits is not None:
            model.start_quant()
        cur = lr * min(1.0, (step + 1) / 300) * (0.5 * (1 + math.cos(math.pi * step / steps)) * 0.98 + 0.02)
        for gr in opt.param_groups:
            gr["lr"] = cur
        ix = torch.randint(0, len(xt), (batch,), generator=g)
        loss = F.cross_entropy(model(xt[ix]).reshape(-1, VOCAB), yt[ix].reshape(-1), ignore_index=-1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 5000 == 0 or step == steps - 1:
            log(f"step {step:6d}  train {loss.item():.4f}  val {evaluate(model, xv, yv):.4f}  {time.time() - t0:.0f}s")
    return model, dict(val=evaluate(model, xv, yv), train=evaluate(model, xt[:20000], yt[:20000]),
                       params=model.n_params(), seconds=round(time.time() - t0, 1),
                       bytes=None if bits is None else model.payload_bytes(bits), steps=steps)


# ---------------------------------------------------------------- payload

def crc32(b):
    return zlib.crc32(b) & 0xFFFFFFFF


def pack_ints(vals, bits):
    """Offset-binary integers, MSB first; ternary packs five trits per byte."""
    qn, _ = qrange(bits)
    u = [int(v) + qn for v in vals]
    if bits == 0:
        u += [1] * (-len(u) % 5)
        return bytes(sum(u[i + j] * 3 ** j for j in range(5)) for i in range(0, len(u), 5))
    acc = "".join(format(v, f"0{bits}b") for v in u)
    acc += "0" * (-len(acc) % 8)
    return int(acc, 2).to_bytes(len(acc) // 8, "big") if acc else b""


def pack(model, cfg):
    """header(16) | alphabet (UTF-8, empty for a-z) | float32 step per tensor | float32 output scale
    | packed weights | zero padding. Returns the 2953 bytes and how many of them are used."""
    bits, alpha = cfg["bits"], alphabet_bytes(ALPHABET)
    ts = model.tensors()
    scales = [float(t.step.detach()) for t in ts] + [float(model.out_scale.detach())]
    body = alpha + struct.pack(f"<{len(scales)}f", *scales)
    body += pack_ints(torch.cat([t.ints().flatten() for t in ts]).tolist(), bits)
    used = HEADER + len(body)
    assert used <= QR_BYTES, used
    body += bytes(QR_BYTES - used)
    head = MAGIC + bytes([FORMAT, ARCH_GRU, bits, VOCAB, CTX, cfg["d"], 0, 0, 0, len(alpha)])
    return head + struct.pack("<I", crc32(head + body)) + body, used


def layout(vocab, d):
    return [("emb", (vocab, d)), ("gru.input", (3 * d, d)), ("gru.hidden", (3 * d, d))]


def unpack(buf):
    """Inverse of pack(): returns hyperparameters and float32 weight arrays."""
    assert len(buf) == QR_BYTES and buf[:2] == MAGIC and buf[2] == FORMAT and buf[3] == ARCH_GRU
    assert struct.unpack("<I", buf[12:16])[0] == crc32(buf[:12] + buf[16:]), "CRC mismatch"
    bits, vocab, ctx, d = buf[4:8]
    alphabet = buf[HEADER:HEADER + buf[11]].decode("utf-8") or AZ
    assert len(alphabet) == vocab - 1
    names = layout(vocab, d)
    n = len(names) + 1
    off = HEADER + buf[11]
    scales = np.frombuffer(buf, "<f4", n, off)
    off += 4 * n
    total = sum(a * b for _, (a, b) in names)
    qn, _ = qrange(bits)
    if bits == 0:
        raw = np.frombuffer(buf, np.uint8, math.ceil(total / 5), off).astype(np.int64)
        ints = np.stack([(raw // 3 ** j) % 3 for j in range(5)], 1).reshape(-1)[:total] - 1
    else:
        bitarr = np.unpackbits(np.frombuffer(buf, np.uint8, math.ceil(total * bits / 8), off))
        ints = bitarr[:total * bits].reshape(total, bits).astype(np.int64) @ (1 << np.arange(bits - 1, -1, -1)) - qn
    w, p = {}, 0
    for (name, shape), s in zip(names, scales):
        k = shape[0] * shape[1]
        w[name] = (ints[p:p + k].astype(np.float32) * np.float32(s)).reshape(shape)
        p += k
    used = off + (math.ceil(total / 5) if bits == 0 else math.ceil(total * bits / 8))
    hp = dict(bits=bits, vocab=vocab, ctx=ctx, d=d, alphabet=alphabet, out_scale=float(scales[-1]),
              params=total, used=used)
    return hp, w


# ---------------------------------------------------------------- reference inference (numpy, float64)

def ref_logits(hp, w, toks):
    """Next-token logits after the sequence toks. Mirrors the JavaScript line by line."""
    d = hp["d"]
    E, wi, wh = (w[n].astype(np.float64) for n in ("emb", "gru.input", "gru.hidden"))
    sig = lambda v: 1 / (1 + np.exp(-v))
    h = np.zeros(d)
    for tok in toks:
        gi, gh = wi @ E[tok], wh @ h
        r = sig(gi[:d] + gh[:d])
        z = sig(gi[d:2 * d] + gh[d:2 * d])
        n = np.tanh(gi[2 * d:] + r * gh[2 * d:])
        h = (1 - z) * n + z * h
    return hp["out_scale"] * (E @ (h / math.sqrt((h * h).mean() + 1e-6)))


def mulberry32(seed):
    a = seed & 0xFFFFFFFF
    def rnd():
        nonlocal a
        a = (a + 0x6D2B79F5) & 0xFFFFFFFF
        t = a
        t = ((t ^ (t >> 15)) * (t | 1)) & 0xFFFFFFFF
        t ^= (t + (((t ^ (t >> 7)) * (t | 61)) & 0xFFFFFFFF)) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296
    return rnd


def generate(logits_fn, alphabet, ctx, rnd=None, temp=1.0, prefix=""):
    """Greedy when rnd is None, otherwise sample with the given uniform generator."""
    toks = [0] + [alphabet.index(c) + 1 for c in prefix]
    while len(toks) < ctx:
        lg = np.asarray(logits_fn(toks), dtype=np.float64)
        if rnd is None:
            nxt = int(np.argmax(lg))
        else:
            p = np.exp((lg - lg.max()) / temp)
            r, acc, nxt = rnd() * p.sum(), 0.0, len(p) - 1
            for i, pi in enumerate(p):
                acc += pi
                if r < acc:
                    nxt = i
                    break
        if nxt == 0:
            break
        toks.append(nxt)
    return "".join(alphabet[t - 1] for t in toks[1:])


def torch_logits_fn(model):
    def fn(toks):
        with torch.no_grad():
            return model(torch.tensor([toks]))[0, -1].double().numpy()
    return fn


# ---------------------------------------------------------------- QR code

def write_qr(payload, out):
    """Standard version 40-L QR code, byte mode. PNG is 8-bit grayscale, 4 px per module, 4-module quiet zone."""
    import segno
    from PIL import Image
    qr = segno.make(payload, version=40, error="l", mode="byte", boost_error=False, micro=False)
    assert qr.version == 40 and qr.error == "L"
    m = np.array([[1 if c else 0 for c in row] for row in qr.matrix], dtype=np.uint8)
    img = np.pad(255 - m * 255, 4, constant_values=255).repeat(4, 0).repeat(4, 1).astype(np.uint8)
    Image.fromarray(img, "L").save(out / "model.png", optimize=True)
    qr.save(str(out / "model.svg"), scale=4, border=4, xmldecl=False, svgclass=None, lineclass=None)
    return qr.mask


def embed_in_page(out):
    """index.html carries the PNG as a data URI, so the page is one file and also works from file://."""
    import base64
    page = out / "index.html"
    if not page.exists():
        if not (ROOT / "index.html").exists():
            return
        shutil.copy(ROOT / "index.html", page)
    a, b = "<!--QR-->", "<!--/QR-->"
    html = page.read_text(encoding="utf-8")
    i, j = html.index(a) + len(a), html.index(b)
    uri = "data:image/png;base64," + base64.b64encode((out / "model.png").read_bytes()).decode()
    page.write_text(html[:i] + f'<img id="qr" alt="QR code" src="{uri}">' + html[j:], encoding="utf-8")


# ---------------------------------------------------------------- entry points

def run_experiment(name, steps, seed=SEED):
    """The seed changes initialisation and batch order; the train/validation split never changes."""
    cfg = EXPERIMENTS[name]
    tag = name + ("" if seed == SEED else f"@seed{seed}") + ("" if steps == 30000 else f"@{steps}steps")
    model, res = train(cfg, steps=steps, seed=seed, log=lambda s: print(f"[{tag}] {s}", flush=True))
    res.update(name=tag, cfg=cfg, seed=seed)
    (ROOT / "runs").mkdir(exist_ok=True)
    (ROOT / "runs" / f"{tag}.json").write_text(json.dumps(res))
    return model, res


def sweep(steps, jobs):
    names, procs = list(EXPERIMENTS), []
    while names or procs:
        while names and len(procs) < jobs:
            n = names.pop(0)
            procs.append(subprocess.Popen([sys.executable, __file__, "--exp", n, "--steps", str(steps)]))
        procs = [p for p in procs if p.poll() is None]
        time.sleep(1)
    print(table())


def table():
    rows = ["| experiment | model | bits/weight | parameters | payload bytes | val nats/char | val bits/char |",
            "|---|---|---|---|---|---|---|"]
    for name, cfg in EXPERIMENTS.items():
        f = ROOT / "runs" / f"{name}.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        k = cfg["kind"]
        desc = {"transformer": lambda: f"transformer, {cfg['layers']} layer, d={cfg['d']}, mlp={cfg['mlp']}",
                "gru": lambda: f"GRU, hidden {cfg['d']}",
                "mlp": lambda: f"MLP, window {cfg['k']}, emb {cfg['e']}, hidden {cfg['hidden']}",
                "ngram": lambda: f"{ {2: 'bigram', 3: 'trigram'}[cfg['n']] } table"}[k]()
        b = "32 (float)" if cfg["bits"] is None else f"{bits_per_weight(cfg['bits']):g}"
        size = r["params"] * 4 if cfg["bits"] is None else r["bytes"]
        fits = "" if size <= QR_BYTES else " (does not fit)"
        rows.append(f"| {name} | {desc} | {b} | {r['params']} | {size}{fits} | {r['val']:.4f} | {r['val'] / math.log(2):.4f} |")
    return "\n".join(rows)


def ship(steps, words=None, out=ROOT, min_len=3, max_len=12):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    train_w, val_w = load_words(words, min_len, max_len)
    if len(train_w) < 500:
        sys.exit(f"only {len(train_w) + len(val_w)} usable words; a few thousand are needed to learn anything")
    configure("".join(sorted(set("".join(train_w + val_w)))), max(map(len, train_w + val_w)))
    cfg = fit_gru(SHIP_BITS)
    print(f"{len(train_w)} training words, {len(val_w)} validation words, alphabet '{ALPHABET}', "
          f"longest word {CTX - 1}, GRU hidden size {cfg['d']}")
    t0 = time.time()
    model, res = train(cfg, steps=steps, data=(train_w, val_w))
    payload, used = pack(model, cfg)
    (out / "model.bin").write_bytes(payload)
    mask = write_qr(payload, out)
    embed_in_page(out)
    torch.save(model.state_dict(), out / "model.pt")   # not shipped; lets tests/parity.py compare against PyTorch

    # everything below is measured on the packed bytes, not on the PyTorch object
    hp, w = unpack(payload)
    ref = lambda toks: ref_logits(hp, w, toks)
    rnd = mulberry32(1)
    samples = [generate(ref, ALPHABET, CTX, rnd, 1.0) for _ in range(30)]
    rnd = mulberry32(2)
    many = [generate(ref, ALPHABET, CTX, rnd, 1.0) for _ in range(5000)]
    known, seen_train = set(train_w) | set(val_w), set(train_w)
    every = {l.strip().lower() for l in open(words or WORDS, encoding="utf-8", errors="ignore")}
    share = lambda test: round(sum(map(test, many)) / len(many), 4)
    metrics = dict(
        model=f"GRU, hidden size {cfg['d']}", parameters=res["params"], bits_per_weight=bits_per_weight(cfg["bits"]),
        alphabet=ALPHABET, context=CTX, payload_bytes=QR_BYTES, used_bytes=used, free_bytes=QR_BYTES - used,
        qr_mask=mask, val_nats=round(res["val"], 4), val_bits=round(res["val"] / math.log(2), 4),
        train_nats=round(res["train"], 4), uniform_nats=round(math.log(VOCAB), 4),
        train_words=len(train_w), val_words=len(val_w),
        steps=steps, train_seconds=round(time.time() - t0, 1), torch=torch.__version__,
        novelty=dict(n=len(many), temperature=1.0, seed=2,
                     not_in_training_set=share(lambda s: s not in seen_train),
                     not_in_filtered_word_list=share(lambda s: s not in known),
                     not_in_source_file=share(lambda s: s not in every),
                     unique=round(len(set(many)) / len(many), 4),
                     mean_length=round(sum(map(len, many)) / len(many), 2)),
        samples_seed1_temp1=samples)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(metrics, indent=1, ensure_ascii=False))
    return model


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--words", help="word list, one word per line (default: the system dictionary)")
    ap.add_argument("--out", default=ROOT, help="where to write model.bin, model.png, model.svg, index.html")
    ap.add_argument("--min-len", type=int, default=3)
    ap.add_argument("--max-len", type=int, default=12)
    ap.add_argument("--exp")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    if a.table:
        print(table())
    elif a.sweep:
        sweep(a.steps, a.jobs)
    elif a.exp:
        run_experiment(a.exp, a.steps, a.seed)
    else:
        ship(a.steps, a.words, a.out, a.min_len, a.max_len)
