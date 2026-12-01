"""pytest tests/test_pack.py -- the payload packer and its inverse."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import train as T


def test_pack_ints_layout():
    assert T.pack_ints([-8, 7, 0, -1], 4) == bytes([0x0F, 0x87])
    assert T.pack_ints([-4, 3, 0], 3) == bytes([0b00011110, 0b00000000])
    assert T.pack_ints([-1, 0, 1, 1, 0], 0) == bytes([0 + 1 * 3 + 2 * 9 + 2 * 27 + 1 * 81])


def test_round_trip_random_model():
    for bits, alphabet, longest in ((4, T.AZ, 12), (5, T.AZ, 12), (3, "абвгдежзиклмнопрстуфхцчшщыьэюя", 9), (0, "abc", 5)):
        T.configure(alphabet, longest)
        cfg = T.fit_gru(bits)
        torch.manual_seed(0)
        model = T.build(cfg)
        model.start_quant()
        payload, used = T.pack(model, cfg)
        assert len(payload) == T.QR_BYTES and used <= T.QR_BYTES
        assert used == model.payload_bytes(bits)
        assert T.GRU(cfg["d"] + 1, bits).payload_bytes(bits) > T.QR_BYTES or cfg["d"] == 255
        hp, w = T.unpack(payload)
        assert (hp["d"], hp["bits"], hp["alphabet"], hp["ctx"], hp["used"]) == (cfg["d"], bits, alphabet, longest + 1, used)
        for (n, _), t in zip(T.layout(T.VOCAB, cfg["d"]), model.tensors()):
            want = (t.ints().float() * t.step.detach()).numpy()
            assert np.array_equal(w[n], want), n
        # the numpy reference and the PyTorch module give the same logits
        toks = [0, 3, 1, 2]
        a = T.ref_logits(hp, w, toks)
        b = T.torch_logits_fn(model)(toks)
        assert np.abs(a - b).max() < 1e-4
    T.configure(T.AZ, 12)


def test_crc_detects_damage():
    cfg = T.fit_gru(4)
    payload, _ = T.pack(T.build(cfg), cfg)
    bad = bytearray(payload)
    bad[500] ^= 1
    try:
        T.unpack(bytes(bad))
    except AssertionError as e:
        assert "CRC" in str(e)
    else:
        raise AssertionError("damage not detected")


def test_shipped_payload_is_readable():
    payload = (T.ROOT / "model.bin").read_bytes()
    hp, w = T.unpack(payload)
    assert hp["vocab"] == len(hp["alphabet"]) + 1
    assert sum(a.size for a in w.values()) == hp["params"] > 1000
