# qrnet

[![ci](https://github.com/RazinAleksandr/qrnet/actions/workflows/ci.yml/badge.svg)](https://github.com/RazinAleksandr/qrnet/actions/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

[English](README.md) | [Русский](README.ru.md) | 简体中文

一个权重能装进一张二维码的语言模型：2953 个字节，会造出看起来像英语的单词。

<img src="model.png" width="370" alt="模型本身：一张版本 40 的二维码">

`papythoreus biferalied intenrisheni yarchage odebrogyal putrrus asitive pudver insooctoma unconfecder`

这是种子为 1 时的前十个样本，没有经过挑选。

在浏览器里试试：https://razinaleksandr.github.io/qrnet/?lang=zh

```
node qrnet.mjs model.png --n 20 --temp 0.8
```

![页面截图](screenshots/zh.png)

## 数据

在 19,687 个留出的词典单词上的验证损失，越低越好。

| 模型 | 字节 | 每个字母的损失（nat） |
|---|---|---|
| 均匀乱猜 | 0 | 3.296 |
| 二元组表，float32 | 2916 | 2.561 |
| 三元组表，每项 1 比特 | 2481 | 2.597 |
| 看最后 4 个字母的 MLP，4 比特 | 2939 | 2.249 |
| Transformer，1 层，5 比特 | 2940 | 2.195 |
| **GRU，4 比特（这张二维码）** | **2947** | **2.179** |
| 同一个 GRU 的 float32 版本 | 23316 | 2.125 |

二维码里装的是 GRU，不是 Transformer。在同样的 2953 字节里试过十六种 Transformer 配置。
GRU 全部胜出，差距约 0.01 nat。

5829 个权重，每个 4 比特。5000 个样本中有 97% 不在词典里。

全部实验、随机种子和 30 个未经挑选的样本见 [docs/experiments.md](docs/experiments.md)（英文）。

## 二维码里有什么

一张标准的版本 40-L 二维码，字节模式，共 2953 字节：

- 16 字节：文件头，含各项尺寸和 CRC32。
- 16 字节：四个 float32 缩放系数。
- 2915 字节：5829 个权重，每个是 4 比特整数。
- 6 字节：未使用。

页面用自带的小型二维码读取器读取像素，不依赖任何库。
任何普通解码器都能得到同样的字节，测试里用 zxing-cpp 验证了这一点。

字节布局和模型公式见 [docs/format.md](docs/format.md)（英文）。

## 训练你自己的模型

```
uv venv && uv pip install -r requirements.txt
uv run train.py
```

在笔记本电脑的 CPU 上大约两分钟。脚本读取 `/usr/share/dict/words`。
在 Linux 上请安装 `wamerican`（Debian、Ubuntu）或 `words`（Fedora）。这份词表和 macOS 的不同，所以数字也会不同。

使用自己的词表，每行一个词：

```
uv run train.py --words names.txt --out build
```

## 作为智能体技能使用

```
npx skills add RazinAleksandr/qrnet
```

或者从 Releases 上传 `qrnet-skill.zip`。然后这样提问：

> 这里有 8000 个芬兰姓氏。做一张能造出新姓氏的二维码，再做一个能运行它的页面。

技能在 [skills/qrnet](skills/qrnet) 目录中。需要带 PyTorch 的 Python 和 Node。

## 局限

- 它只会造出像单词的字符串，什么也不懂。
- 大约 3% 的输出是它见过或碰巧猜中的真实单词。
- 单词最长 12 个字母，更长的会被截断。
- 读取器只认干净、未旋转的图片，不支持摄像头和照片。
- 页面不使用二维码的纠错码。CRC32 能发现读错，但不能修复。
- 这些数字来自一台机器和一份词表。

## 许可证

MIT。训练数据是属于公有领域的 Webster's Second 词表，不包含在本仓库中。
