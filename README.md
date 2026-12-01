# qrnet

[![ci](https://github.com/RazinAleksandr/qrnet/actions/workflows/ci.yml/badge.svg)](https://github.com/RazinAleksandr/qrnet/actions/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

English | [Русский](README.ru.md) | [简体中文](README.zh-CN.md)

A language model whose weights fit in one QR code: 2,953 bytes that invent English-looking words.

<img src="model.png" width="370" alt="The model: a version 40 QR code">

`papythoreus biferalied intenrisheni yarchage odebrogyal putrrus asitive pudver insooctoma unconfecder`

These are the first ten samples at seed 1. Nobody picked them.

Try it in the browser: https://razinaleksandr.github.io/qrnet/

```
node qrnet.mjs model.png --n 20 --temp 0.8
```

![The page](screenshots/en.png)

## Numbers

Validation loss on 19,687 held-out dictionary words. Lower is better.

| Model | Bytes | Nats per letter |
|---|---|---|
| Guessing uniformly | 0 | 3.296 |
| Bigram table, float32 | 2916 | 2.561 |
| Trigram table, 1 bit per entry | 2481 | 2.597 |
| MLP over the last 4 letters, 4-bit | 2939 | 2.249 |
| Transformer, 1 layer, 5-bit | 2940 | 2.195 |
| **GRU, 4-bit (this QR code)** | **2947** | **2.179** |
| The same GRU in float32 | 23316 | 2.125 |

The code holds a GRU, not a transformer. Sixteen transformer configurations were tried in the same 2,953 bytes.
The GRU beat all of them, by about 0.01 nats.

5,829 weights, 4 bits each. 97% of 5,000 samples are not in the dictionary.

All runs, seeds and the 30 uncurated samples: [docs/experiments.md](docs/experiments.md).

## What is inside the QR

A standard version 40-L code, byte mode, 2,953 bytes:

- 16 bytes: header with sizes and a CRC32.
- 16 bytes: four float32 scales.
- 2,915 bytes: 5,829 weights as 4-bit integers.
- 6 bytes: unused.

The page reads the pixels with its own small QR reader. No libraries.
Any ordinary decoder gets the same bytes; the tests check this with zxing-cpp.

Byte layout and the model's equations: [docs/format.md](docs/format.md).

## Train your own

```
uv venv && uv pip install -r requirements.txt
uv run train.py
```

About two minutes on a laptop CPU. It reads `/usr/share/dict/words`.
On Linux, install `wamerican` (Debian, Ubuntu) or `words` (Fedora). That list differs from the macOS one, so the numbers will differ too.

Your own list, one word per line:

```
uv run train.py --words names.txt --out build
```

## Use it as an agent skill

```
npx skills add RazinAleksandr/qrnet
```

Or upload `qrnet-skill.zip` from Releases. Then ask:

> Here is a list of 8,000 Finnish surnames. Make a QR code that invents new ones, and a page that runs it.

The skill is in [skills/qrnet](skills/qrnet). It needs Python with PyTorch, and Node.

## Limits

- It invents word-shaped strings. It understands nothing.
- About 3% of its output is real words it has seen or guessed.
- Words stop at 12 letters, so long ones come out cut.
- The reader needs a clean, unrotated image. No camera, no photos.
- The page skips QR error correction. A CRC32 catches bad reads but cannot repair them.
- The numbers come from one machine and one word list.

## License

MIT. The training data is the public-domain Webster's Second word list and is not in this repository.
