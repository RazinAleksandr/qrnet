---
name: qrnet
description: Trains a tiny character-level model on any word list and packs it into a single QR code with a web page that runs it. Use when asked for a name or word generator that fits in a QR code, or for a tiny generative model that runs on a page.
---

# qrnet

Turn a word list into a QR code that is a generative model. The result is one image
(`model.png`, 2953 bytes of payload) and one self-contained `index.html` that reads the
pixels and invents new words in the style of the list.

The model is a GRU with about 5,800 four-bit weights. It learns what words in the list
look like. It does not know meanings, and it cannot write sentences.

## Requirements

- Python 3.10+ with `torch`, `numpy`, `segno`, `pillow` (see `scripts/requirements.txt`). CPU is enough.
- Node 18+ for the check in step 5. No npm packages.
- With `uv`: `uv venv && uv pip install -r scripts/requirements.txt`, then run with `uv run`.
  Without it: `python -m venv .venv && .venv/bin/pip install torch numpy segno pillow`.

## Steps

### 1. Prepare the word list

A plain UTF-8 text file, one word per line. Names, product names, place names, words of
one language: anything where the items are single words.

How the vocabulary is derived:

- Every line is lower-cased. Lines with anything other than letters (spaces, digits, hyphens, apostrophes) are dropped.
- Lines shorter than `--min-len` (default 3) or longer than `--max-len` (default 12, at most 31) are dropped.
- The alphabet is every character left. It is stored in the QR code, so any script with a small alphabet works: Latin with accents, Cyrillic, Greek.

Limits to tell the user about:

- At most 60 different characters. Each one costs about 15 bytes of the 2953, so strip rare characters first. Chinese or Japanese will not fit.
- Case is lost. Capitalise the output yourself if the list was names.
- A few thousand words are needed. Under 500 the script refuses. With one or two thousand the model mostly memorises the list.

### 2. Train

```
python scripts/train.py --words words.txt --out build
```

About two minutes on a laptop CPU with the default 30,000 steps. `--steps 10000` is a
reasonable quick try. The first line of output shows how many words survived the filter and
the alphabet: check that it is what the user expects.

### 3. Check the numbers

Read `build/metrics.json` and report these to the user, as measured:

- `val_nats`: loss on the held-out 10%. Compare with `uniform_nats` (a model that knows nothing). Lower is better. If `train_nats` is far below `val_nats`, the list is too small.
- `novelty.not_in_training_set`: share of 5,000 samples that are new. Near 0 means the model is reciting the list.
- `samples_seed1_temp1`: 30 samples, not hand-picked. Show them as they are.
- `free_bytes`: unused bytes in the QR code.

### 4. The QR code and the page

`train.py` has already written them into `build/`:

- `model.png` and `model.svg`: the QR code (version 40, error correction L). This is the model.
- `model.bin`: the same 2953 bytes as a file.
- `index.html`: the page, with the QR code embedded. It works from `file://` and from any static host.

The page text still describes the English demo. Edit the three `lead:` strings near
`const TEXT` in `build/index.html`, the `<title>`, and the footer link to describe the new list.

### 5. Verify

```
node scripts/qrnet.mjs build/model.png --check build/metrics.json
node scripts/qrnet.mjs build/model.png --info
node scripts/qrnet.mjs build/model.png --n 20 --temp 0.8
```

The first command reads the weights back out of the image and must print
`30/30 samples match the Python reference`. If it does not, do not hand over the result.
Options for generation: `--temp` (lower is safer, higher is stranger), `--prefix ab`, `--seed 1`.

## Notes

- The QR reader in the page and in `qrnet.mjs` only handles a clean, unrotated image of this exact kind. A phone photo will not work. A checksum catches bad reads.
- A printed code can be scanned by a standard QR reader that supports binary payloads to recover the bytes, but generation happens in the page or the CLI.
- Do not edit `model.png` by hand or re-encode it as JPEG.
