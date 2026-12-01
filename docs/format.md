# What is in the QR code

`model.png` is a standard QR code: version 40 (177×177 modules), error correction level L,
one byte-mode segment of exactly 2953 bytes. Those bytes are also in `model.bin`.

## Payload

| offset | size | content |
|---|---|---|
| 0 | 2 | magic `QN` |
| 2 | 1 | format version, 1 |
| 3 | 1 | architecture, 1 = GRU |
| 4 | 1 | bits per weight (4 in the shipped model) |
| 5 | 1 | vocabulary size V (27: end-of-word plus a–z) |
| 6 | 1 | context (13: start token plus up to 12 letters) |
| 7 | 1 | hidden size d (29) |
| 8 | 3 | reserved, zero |
| 11 | 1 | alphabet length A in bytes; 0 means a–z |
| 12 | 4 | CRC32 of bytes 0–11 and 16–2952, little-endian |
| 16 | A | alphabet as UTF-8, one character per token (absent for a–z) |
| 16+A | 16 | four float32, little-endian: step size of each tensor, then the output scale |
| 32+A | 2915 | weights |
| 2947 | 6 | unused, zero |

The last two rows are for the shipped model (A = 0).

## Weights

Three tensors, row-major, each row is one output unit:

| name | shape | weights | bytes |
|---|---|---|---|
| `emb` | 27×29 | 783 | 391.5 |
| `gru.input` | 87×29 | 2523 | 1261.5 |
| `gru.hidden` | 87×29 | 2523 | 1261.5 |

5,829 weights in total. Each is a 4-bit integer q from −8 to 7, stored as q + 8, most
significant bit first, with no padding between tensors. The real weight is q × step, where
step is that tensor's float32.

## The model

Token 0 starts and ends a word. Token i is the i-th letter of the alphabet.

```
x  = emb[token]
gi = gru.input · x          gh = gru.hidden · h
r  = sigmoid(gi[0:d]  + gh[0:d])
z  = sigmoid(gi[d:2d] + gh[d:2d])
n  = tanh(gi[2d:3d] + r * gh[2d:3d])
h  = (1 - z) * n + z * h
logits = output_scale * emb · (h / sqrt(mean(h²) + 1e-6))
```

`h` starts at zero. There are no biases. The output layer is the embedding matrix again.
Sampling divides the logits by the temperature, takes a softmax and draws from it.
A word ends when token 0 is drawn or after 12 letters.

## Reading the image without a library

`decodeQR` in `qrnet.mjs` (the same code is in `index.html`) does only what a clean image needs:

1. Find the bounding box of the dark pixels and divide it into 177×177 cells. Sample each cell's centre.
2. Check that the timing patterns alternate. Read the 15 format bits next to the top-left finder, check their BCH code, take the mask number, require level L.
3. Walk the data modules in the standard zigzag, skipping finders, timing, alignment patterns, format and version areas. Undo the mask. That gives 3706 codewords.
4. Undo the interleaving: 19 blocks of 118 data codewords and 6 blocks of 119. The last 750 codewords are Reed–Solomon error correction and are ignored.
5. Read the 4-bit mode (byte), the 16-bit length (2953), then the bytes.
6. Check the CRC32 from the header. This replaces error correction: a wrong read is detected, not repaired.

A phone or any standard decoder can still use the error correction. `tests/parity.py`
decodes `model.png` with zxing-cpp and compares the bytes with `model.bin`.

## Checks

```
node --test                          # QR reader, PNG reader, inference, 14 tests
pytest tests                         # pack and unpack round trip
python tests/parity.py --browser     # PyTorch = numpy = Node = headless Chrome, plus zxing-cpp
```

`tests/parity.py` compares greedy decoding from 27 prefixes and 30 sampled words (seed 1)
across the four implementations. The outputs are identical. PyTorch float32 logits differ from the
float64 reference by about 5e-7.
