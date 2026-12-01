#!/usr/bin/env python3
"""Check that every implementation computes the same thing from the same QR code.

    python tests/parity.py            PyTorch vs numpy reference vs Node CLI, plus a third-party QR decoder
    python tests/parity.py --browser  also headless Chrome on index.html?selftest=1
    python tests/parity.py --write    refresh tests/expected.json (what `node --test` compares against)

The PyTorch leg needs model.pt, which `train.py` leaves behind; without it that leg is skipped.
"""
import json, re, subprocess, sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import train as T

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def selftest(logits_fn, payload, hp):
    params, used, ab, ctx = hp["params"], hp["used"], hp["alphabet"], hp["ctx"]
    rnd = T.mulberry32(1)
    samples = [T.generate(logits_fn, ab, ctx, rnd, 1.0) for _ in range(30)]
    greedy = [T.generate(logits_fn, ab, ctx, None, 1.0, p) for p in [""] + list(ab)]
    crc = int.from_bytes(payload[12:16], "little")
    return dict(crc32=f"{crc:08x}", params=params, used=used, greedy=greedy, samples=samples)


def main():
    payload = (ROOT / "model.bin").read_bytes()
    hp, w = T.unpack(payload)
    T.configure(hp["alphabet"], hp["ctx"] - 1)
    cfg = dict(kind="gru", bits=hp["bits"], d=hp["d"])
    params, used = hp["params"], hp["used"]
    print(f"payload: {len(payload)} bytes, {used} used, {len(payload) - used} free, "
          f"{params} weights at {T.bits_per_weight(hp['bits']):g} bits")

    results = {"numpy reference (model.bin)": selftest(lambda t: T.ref_logits(hp, w, t), payload, hp)}

    # third-party decoder: is model.png a standard QR code holding exactly model.bin?
    import zxingcpp
    from PIL import Image
    found = zxingcpp.read_barcodes(Image.open(ROOT / "model.png"))
    assert len(found) == 1, f"zxing-cpp found {len(found)} codes"
    ok = bytes(found[0].bytes) == payload
    print(f"zxing-cpp: format {found[0].format}, {len(found[0].bytes)} bytes, equal to model.bin: {ok}")
    assert ok

    ckpt = ROOT / "model.pt"
    if ckpt.exists():
        model = T.build(cfg)
        model.load_state_dict(torch.load(ckpt))
        for t in model.tensors():
            t.on = True
        repacked, _ = T.pack(model, cfg)
        print(f"PyTorch checkpoint re-packs to model.bin: {repacked == payload}")
        assert repacked == payload
        results["PyTorch quantised model"] = selftest(T.torch_logits_fn(model), payload, hp)
        # validation loss of the quantised module, and of a plain float module loaded with the unpacked bytes
        _, val_w = T.load_words()
        xv, yv = T.encode(val_w)
        plain = T.build({**cfg, "bits": None})
        for t, (name, _) in zip(plain.tensors(), T.layout(hp["vocab"], hp["d"])):
            t.w.data = torch.from_numpy(w[name].copy())
        plain.out_scale.data = torch.tensor(hp["out_scale"])
        print(f"validation loss: quantised module {T.evaluate(model, xv, yv):.4f}, "
              f"weights unpacked from model.bin {T.evaluate(plain, xv, yv):.4f} nats/char")
        toks = [0, 3, 2, 1]
        diff = np.abs(T.torch_logits_fn(model)(toks) - T.ref_logits(hp, w, toks)).max()
        print(f"max |logit difference| PyTorch float32 vs numpy float64 on one input: {diff:.2e}")
    else:
        print("model.pt not found: skipping the PyTorch leg (run train.py first)")

    out = subprocess.run(["node", str(ROOT / "qrnet.mjs"), str(ROOT / "model.png"), "--selftest"],
                         capture_output=True, text=True, check=True).stdout
    results["Node CLI (model.png)"] = json.loads(out)

    if "--browser" in sys.argv:
        dom = subprocess.run([CHROME, "--headless=new", "--dump-dom", "--virtual-time-budget=5000",
                              f"file://{ROOT}/index.html?selftest=1"], capture_output=True, text=True).stdout
        m = re.search(r'<pre id="selftest">(.*?)</pre>', dom, re.S)
        assert m and m.group(1), "the page did not write a self-test result"
        results["headless Chrome (index.html)"] = json.loads(m.group(1).replace("&quot;", '"'))

    ref = results["numpy reference (model.bin)"]
    for name, r in results.items():
        print(f"{'OK  ' if r == ref else 'DIFF'} {name}: greedy '{r['greedy'][0]}', "
              f"{len(r['greedy'])} greedy + {len(r['samples'])} sampled words, crc {r['crc32']}")
    assert all(r == ref for r in results.values()), "implementations disagree"
    print(f"all {len(results)} implementations agree")
    print("greedy by first letter:", " ".join(ref["greedy"]))
    print("30 samples, seed 1, temperature 1:", " ".join(ref["samples"]))

    if "--write" in sys.argv:
        (ROOT / "tests" / "expected.json").write_text(json.dumps(ref, indent=1) + "\n")
        print("wrote tests/expected.json")


if __name__ == "__main__":
    main()
