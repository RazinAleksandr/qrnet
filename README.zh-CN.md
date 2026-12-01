# qrnet

[![ci](https://github.com/RazinAleksandr/qrnet/actions/workflows/ci.yml/badge.svg)](https://github.com/RazinAleksandr/qrnet/actions/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

[English](README.md) | [Русский](README.ru.md) | **简体中文**

这个二维码就是一个神经网络。它会造出听起来像英语、但并不存在的单词。

<img src="model.png" width="370" alt="装着整个神经网络的二维码">

`stonebly` · `untrofly` · `glanitic` · `pronart` · `coppiace` · `potophic`

**[打开页面，点“生成”](https://razinaleksandr.github.io/qrnet/?lang=zh)**

## 这是怎么回事

神经网络其实是一长串数字。通常这串数字要占好几个 GB。

这里它只有 2,953 字节，正好是一个二维码能装下的量。所以整个网络就存在上面这张图里，没有别的文件。

页面读取这张图，从黑白方块里取出数字，然后直接在浏览器里运行网络。网络一个字母一个字母地写出单词。

它从一本英语词典里学会了单词长什么样，但不知道它们是什么意思。

![页面：左边是二维码，中间是造出来的单词](screenshots/zh.png)

## 有什么用

这是个玩具。它说明一个能用的语言模型可以小到什么程度：小到能印在贴纸上。

它也是一套工具。给它你自己的词表，它就生成一个二维码，按同样的风格造新词：姓氏、产品名、地名、咒语。

## 试一试

浏览器里：https://razinaleksandr.github.io/qrnet/?lang=zh

终端里，只需要 Node：

```
git clone https://github.com/RazinAleksandr/qrnet && cd qrnet
node qrnet.mjs model.png --n 10
```

## 做一个自己的

把单词放进一个文件，每行一个。然后：

```
uv venv && uv pip install -r requirements.txt
uv run train.py --words names.txt --out build
```

在笔记本电脑上大约两分钟。你会得到一个二维码和一个能运行它的页面。

也可以交给智能体来做。安装技能：

```
npx skills add RazinAleksandr/qrnet
```

在 Claude 或 ChatGPT 应用里，上传 [Releases](https://github.com/RazinAleksandr/qrnet/releases/latest) 中的 `qrnet-skill.zip`。然后这样说：

> 这是 8,000 个芬兰姓氏。做一个能造出新姓氏的二维码，再做一个运行它的页面。

## 效果如何

它写出的 5,000 个单词里，97% 不在词典中。也就是说它是在造词，不是在照抄。

我们把它和几种同样能装进 2,953 字节的简单方法做了比较。数值越低越好：

| 一个二维码能装下的东西 | 误差 |
|---|---|
| 随机猜字母 | 3.30 |
| 字母对的统计表 | 2.56 |
| 小型 Transformer（ChatGPT 所用的那类网络） | 2.19 |
| **这个二维码里的网络** | **2.18** |

二维码里装的是 GRU，一种更早的结构。在这个大小下，它以微弱优势胜过了试过的所有 Transformer。

全部实验：[docs/experiments.md](docs/experiments.md)。字节如何排布：[docs/format.md](docs/format.md)。

## 局限

- 它生成的是像单词的字符串。它什么都不理解。
- 每 100 个词里大约有 3 个是真词。
- 单词最长 12 个字母。
- 页面读的是干净的图片文件。用手机摄像头对着二维码扫是不行的。

## 许可证

MIT
