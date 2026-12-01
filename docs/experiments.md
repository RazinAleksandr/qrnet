# Experiments

Everything here was measured on one machine (Apple M4 Pro, CPU only, PyTorch 2.15.0) with `train.py` as committed.
Re-run any row with `uv run train.py --exp NAME`, or all of them with `uv run train.py --sweep`.

## Setup

- Data: `/usr/share/dict/words` on macOS (Webster's Second, 235,976 lines). Lower-cased, letters only, 3 to 12 letters, deduplicated: 196,875 words. A fixed shuffle holds out 10%: 177,188 for training, 19,687 for validation.
- Loss: cross-entropy per predicted character, in nats. The end-of-word token counts as a character. Bits per character is nats divided by ln 2. A model that knows nothing scores ln 27 = 3.2958.
- Budget: one version 40-L QR code holds 2953 bytes. "Payload bytes" is the header, the per-tensor scales and the packed weights.
- Training: 30,000 steps, batch 256, AdamW, cosine learning rate from 4e-3. The first 25% of steps are float. Then every weight tensor gets a learned step size (LSQ) and is rounded in the forward pass with a straight-through estimator. The reported loss of a quantised model is computed with the rounded weights, the same integers that go into the QR code.
- All transformers: decoder-only, tied input and output embeddings, no biases, parameter-free RMS norm, ReLU MLP, learned positions, 2 heads unless noted.
- GRU: one layer, hidden size equal to embedding size, tied output embedding, no biases.
- "ternary" stores five weights per byte (1.6 bits each).

## Results, one seed

| experiment | model | bits/weight | parameters | payload bytes | val nats/char | val bits/char |
|---|---|---|---|---|---|---|
| tf1-8bit | transformer, 1 layer, d=16, mlp=38 | 8 | 2880 | 2932 | 2.2171 | 3.1986 |
| tf1-6bit | transformer, 1 layer, d=20, mlp=36 | 6 | 3840 | 2932 | 2.1969 | 3.1694 |
| tf1-5bit | transformer, 1 layer, d=22, mlp=41 | 5 | 4620 | 2940 | 2.1948 | 3.1664 |
| tf1-4bit | transformer, 1 layer, d=24, mlp=52 | 4 | 5760 | 2932 | 2.1935 | 3.1646 |
| tf1-3bit | transformer, 1 layer, d=28, mlp=62 | 3 | 7728 | 2950 | 2.2057 | 3.1822 |
| tf1-2bit | transformer, 1 layer, d=36, mlp=69 | 2 | 11592 | 2950 | 2.2525 | 3.2497 |
| tf1-ternary | transformer, 1 layer, d=40, mlp=81 | 1.6 | 14480 | 2948 | 2.2967 | 3.3135 |
| tf1-4bit-wide-mlp | transformer, 1 layer, d=20, mlp=85 | 4 | 5800 | 2952 | 2.1962 | 3.1684 |
| tf1-4bit-wide-d | transformer, 1 layer, d=26, mlp=39 | 4 | 5772 | 2938 | 2.1911 | 3.1611 |
| tf1-4bit-1head | transformer, 1 layer, d=24, mlp=52 | 4 | 5760 | 2932 | 2.2024 | 3.1774 |
| tf1-4bit-4heads | transformer, 1 layer, d=24, mlp=52 | 4 | 5760 | 2932 | 2.1938 | 3.1650 |
| tf2-5bit | transformer, 2 layer, d=14, mlp=44 | 5 | 4592 | 2946 | 2.1922 | 3.1626 |
| tf2-4bit | transformer, 2 layer, d=16, mlp=47 | 4 | 5696 | 2924 | 2.2048 | 3.1808 |
| tf2-3bit | transformer, 2 layer, d=20, mlp=45 | 3 | 7600 | 2926 | 2.2133 | 3.1931 |
| tf2-2bit | transformer, 2 layer, d=24, mlp=61 | 2 | 11424 | 2932 | 2.2510 | 3.2475 |
| tf2-ternary | transformer, 2 layer, d=28, mlp=62 | 1.6 | 14336 | 2944 | 2.2873 | 3.2999 |
| bigram-f32 | bigram table | 32 (float) | 729 | 2916 | 2.5613 | 3.6951 |
| bigram-8bit | bigram table | 8 | 729 | 749 | 2.5611 | 3.6949 |
| trigram-1bit | trigram table | 1 | 19683 | 2481 | 2.5970 | 3.7467 |
| trigram-f32 | trigram table | 32 (float) | 19683 | 78732 (does not fit) | 2.3006 | 3.3190 |
| tf1-f32 | transformer, 1 layer, d=24, mlp=52 | 32 (float) | 5760 | 23040 (does not fit) | 2.1441 | 3.0933 |
| mlp-4bit | MLP, window 4, emb 8, hidden 95 | 4 | 5821 | 2939 | 2.2485 | 3.2438 |
| mlp-3bit | MLP, window 4, emb 10, hidden 112 | 3 | 7774 | 2944 | 2.2560 | 3.2547 |
| gru-6bit | GRU, hidden 23 | 6 | 3795 | 2879 | 2.1819 | 3.1478 |
| gru-5bit | GRU, hidden 25 | 5 | 4425 | 2798 | 2.1813 | 3.1470 |
| gru-4bit | GRU, hidden 29 | 4 | 5829 | 2947 | 2.1787 | 3.1432 |
| gru-3bit | GRU, hidden 33 | 3 | 7425 | 2817 | 2.2028 | 3.1780 |
| gru-2bit | GRU, hidden 41 | 2 | 11193 | 2831 | 2.2494 | 3.2451 |
| gru-ternary | GRU, hidden 47 | 1.6 | 14523 | 2937 | 2.2575 | 3.2568 |
| gru-f32 | GRU, hidden 29 | 32 (float) | 5829 | 23316 (does not fit) | 2.1247 | 3.0653 |

## Seeds

The differences above are small, so the closest candidates were trained three times (seeds 1337, 2, 3). Only initialisation and batch order change; the data split is fixed.

| experiment | seed 1337 | seed 2 | seed 3 | mean |
|---|---|---|---|---|
| gru-4bit | 2.1787 | 2.1874 | 2.1809 | 2.1823 |
| gru-3bit | 2.2028 | 2.1977 | 2.2047 | 2.2017 |
| tf1-5bit | 2.1948 | 2.1936 | 2.1919 | 2.1934 |
| tf2-5bit | 2.1922 | 2.1980 | 2.1958 | 2.1953 |
| tf1-4bit | 2.1935 | 2.2033 | 2.2015 | 2.1994 |

Twice as many steps (60,000): gru-4bit 2.1827, tf1-4bit 2.1879. No gain for the GRU, a small one for the transformer. The default stays at 30,000.

## What the numbers say

- The GRU wins. Its worst seed (2.1874) is better than the best transformer run at 30,000 steps (2.1911). The margin is about 0.01 nats per character, which is small, but it held in every comparison. That is why the QR code holds a GRU and the project does not call itself a GPT.
- Four bits per weight is the sweet spot for the GRU. Five and six bits are within noise of it. Three bits and below lose: more weights do not make up for the coarser values.
- For the transformer, 4, 5 and 6 bits are within noise of each other. 8 bits leaves too few weights; 2 bits and ternary are clearly worse.
- A second transformer layer does not help at this size.
- Quantisation costs 0.054 nats for the GRU (2.1247 float, 2.1787 at 4 bits) and 0.049 for the transformer.
- Every neural model beats the tables. A float32 bigram table almost fills the code by itself and scores 2.5613. A trigram table only fits at 1 bit per entry and is worse than the bigram. A float32 trigram (2.3006) would need 27 QR codes.
- Against the bigram table, the shipped model saves 0.38 nats (0.55 bits) per character.

## The shipped model

`uv run train.py` took 2 min 13 s and produced:

| | |
|---|---|
| model | GRU, hidden size 29 |
| weights | 5,829 at 4 bits |
| payload | 2947 of 2953 bytes used, 6 free |
| validation loss | 2.1787 nats/char, 3.1432 bits/char |
| training loss (first 20,000 words) | 2.1711 nats/char |

Novelty, from 5,000 samples at temperature 1.0, seed 2, generated from the packed bytes:

| | |
|---|---|
| not in the training set | 97.50% |
| not in training or validation set | 97.24% |
| not anywhere in the 235,976-line dictionary | 97.02% |
| distinct | 99.92% |
| mean length | 8.4 letters |

Thirty samples, temperature 1.0, seed 1, in the order they came out:

```
papythoreus biferalied intenrisheni yarchage odebrogyal putrrus asitive pudver insooctoma unconfecder bimbrcypt cawersally caginesser pendelyted argecter inellosagio fisomer unllabrate eouce papholazy taninencer nadjectia amorpiouciv sonebard mistioder tradmaster poricatian caug mevin paryansion
```

Greedy decoding (always the most likely letter), from the empty prefix and then from each letter a to z:

```
stringer antrical baring conserian dereron enteronic forther granger heronic intrister janger kering ling mangeric nononoster overting preconding quanting rearder stringer tricher unstring visting wingle xynograph yaring zononic
```

## The skill, on another list

To test `skills/qrnet`, the zip was unpacked into a temporary folder and trained on a different list: the 8,837 dictionary entries ending in -ous, -ish or -ful (6,621 after filtering; 5,959 train, 662 validation). Same command, 1 min 52 s.

- Validation loss 1.6176 nats/char, training loss 1.4839: the gap shows the list is small for this model.
- 97.50% of 5,000 samples are not in the training set, 98.54% are distinct.
- `node qrnet.mjs build/model.png --check build/metrics.json` printed `30/30 samples match the Python reference`.
- First ten samples, seed 1: panyserous nambaleful anhomatous muxeraceous cacothyrous unurracrivou rapterful homochylous coquaceous oscifumorous.

A second, throwaway run used the same words rewritten in Cyrillic letters (22-letter alphabet, stored in the payload as UTF-8). It was only there to exercise the alphabet field: Node and headless Chrome both reproduced the Python samples.
