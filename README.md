# qrnet

[![ci](https://github.com/RazinAleksandr/qrnet/actions/workflows/ci.yml/badge.svg)](https://github.com/RazinAleksandr/qrnet/actions/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**English** | [Русский](README.ru.md) | [简体中文](README.zh-CN.md)

This QR code is a neural network. It invents words that sound English but do not exist.

<img src="model.png" width="370" alt="A QR code that holds a whole neural network">

`stonebly` · `untrofly` · `glanitic` · `pronart` · `coppiace` · `potophic`

**[Open the page and press Generate](https://razinaleksandr.github.io/qrnet/)**

## What is going on

A neural network is a long list of numbers. Usually that list takes gigabytes.

Here the list is 2,953 bytes, which is exactly what one QR code can hold. So the whole network is stored in the picture above. There is no other file.

The page looks at the picture, reads the numbers out of the black and white squares, and runs the network in your browser. The network writes words one letter at a time.

It learned from an English dictionary what words look like. It does not know what they mean.

![The page: the QR code on the left, invented words in the middle](screenshots/en.png)

## Why

It is a toy. It shows how small a working language model can be: small enough to print on a sticker.

It is also a kit. Give it your own list of words and it makes a QR code that invents new ones in the same style: surnames, product names, place names, spells.

## Try it

In the browser: https://razinaleksandr.github.io/qrnet/

In a terminal, with Node and nothing else:

```
git clone https://github.com/RazinAleksandr/qrnet && cd qrnet
node qrnet.mjs model.png --n 10
```

## Make your own

Put your words in a file, one per line. Then:

```
uv venv && uv pip install -r requirements.txt
uv run train.py --words names.txt --out build
```

It takes about two minutes on a laptop. You get a QR code and a page that runs it.

Or let an agent do it. Install the skill:

```
npx skills add RazinAleksandr/qrnet
```

For the Claude or ChatGPT apps, upload `qrnet-skill.zip` from [Releases](https://github.com/RazinAleksandr/qrnet/releases/latest). Then ask:

> Here is a list of 8,000 Finnish surnames. Make a QR code that invents new ones, and a page that runs it.

## How good is it

Out of 5,000 words it wrote, 97% are not in the dictionary. So it invents, it does not copy.

It was compared with simpler methods that fit in the same 2,953 bytes. Lower is better:

| What fits in one QR code | Error |
|---|---|
| Guessing letters at random | 3.30 |
| Table of letter pairs | 2.56 |
| Small transformer (the kind of network behind ChatGPT) | 2.19 |
| **The network in this QR code** | **2.18** |

The network in the code is a GRU, an older design. At this size it beat every transformer that was tried, by a small margin.

All experiments: [docs/experiments.md](docs/experiments.md). How the bytes are laid out: [docs/format.md](docs/format.md).

## Limits

- It makes word-shaped strings. It understands nothing.
- About 3 words in 100 are real ones.
- Words stop at 12 letters.
- The page reads a clean image file. Pointing a phone camera at the code does not work.

## License

MIT
