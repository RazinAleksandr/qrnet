#!/usr/bin/env node
// qrnet: read a language model out of a QR code and let it invent words.
//   node qrnet.mjs model.png --n 20 --temp 0.8 [--prefix qu] [--seed 1] [--greedy] [--info] [--selftest] [--check metrics.json]
// No dependencies. The block between the two "core" markers is repeated verbatim in index.html.
import { inflateSync } from 'node:zlib';
import { readFileSync, realpathSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

// ---- core begin ----
const N = 177;                      // modules per side of a version 40 QR code
const BLOCKS = 25, SHORT = 19, SHORT_LEN = 118, DATA = 2956, CODEWORDS = 3706, PAYLOAD = 2953;
const ALIGN = [6, 30, 58, 86, 114, 142, 170];

let crcTable;
function crc32(bytes, crc = 0) {
  if (!crcTable) {
    crcTable = new Uint32Array(256);
    for (let n = 0; n < 256; n++) {
      let c = n;
      for (let k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320 ^ (c >>> 1) : c >>> 1;
      crcTable[n] = c;
    }
  }
  crc = ~crc;
  for (const b of bytes) crc = crcTable[(crc ^ b) & 255] ^ (crc >>> 8);
  return ~crc >>> 0;
}

// True for modules that carry no data: finders, separators, timing, alignment, format and version info.
function isFunction(x, y) {
  if ((x < 9 && y < 9) || (x >= N - 8 && y < 9) || (x < 9 && y >= N - 8)) return true;
  if (x === 6 || y === 6) return true;
  if ((x < 6 && y >= N - 11) || (y < 6 && x >= N - 11)) return true;
  for (const ay of ALIGN) for (const ax of ALIGN) {
    if ((ax === 6 && ay === 6) || (ax === 170 && ay === 6) || (ax === 6 && ay === 170)) continue;
    if (Math.abs(x - ax) <= 2 && Math.abs(y - ay) <= 2) return true;
  }
  return false;
}

const MASKS = [
  (x, y) => (x + y) % 2 === 0,
  (x, y) => y % 2 === 0,
  (x, y) => x % 3 === 0,
  (x, y) => (x + y) % 3 === 0,
  (x, y) => ((x / 3 | 0) + (y / 2 | 0)) % 2 === 0,
  (x, y) => (x * y) % 2 + (x * y) % 3 === 0,
  (x, y) => ((x * y) % 2 + (x * y) % 3) % 2 === 0,
  (x, y) => ((x + y) % 2 + (x * y) % 3) % 2 === 0,
];

// Reads a clean, axis-aligned version 40-L QR code from 8-bit grey pixels.
// No error correction: the payload carries its own CRC32, checked in loadModel().
// `where` says what each module is: -2 function pattern, -1 error correction, otherwise the
// index of the data bit it holds (bits 0..19 are the QR mode and length, the payload starts at 20).
function decodeQR(px, w, h) {
  let x0 = w, y0 = h, x1 = -1, y1 = -1;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (px[y * w + x] < 128) {
    if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
  }
  const size = x1 - x0 + 1, unit = size / N;
  if (x1 < 0 || unit < 1 || Math.abs(size - (y1 - y0 + 1)) > unit / 2) throw new Error('no square QR code found in the image');
  const dark = (x, y) => px[Math.floor(y0 + (y + 0.5) * unit) * w + Math.floor(x0 + (x + 0.5) * unit)] < 128 ? 1 : 0;
  for (let i = 8; i < N - 8; i++) {
    if (dark(i, 6) !== (i + 1) % 2 || dark(6, i) !== (i + 1) % 2) throw new Error('not a clean version 40 QR code (timing pattern does not match)');
  }

  // format information: 2 bits of error correction level, 3 bits of mask, 10 bits of BCH code
  let fmt = 0;
  for (let i = 0; i < 6; i++) fmt |= dark(8, i) << i;
  fmt |= dark(8, 7) << 6 | dark(8, 8) << 7 | dark(7, 8) << 8;
  for (let i = 9; i < 15; i++) fmt |= dark(14 - i, 8) << i;
  fmt ^= 0x5412;
  const five = fmt >> 10;
  let rem = five;
  for (let i = 0; i < 10; i++) rem = (rem << 1) ^ ((rem >> 9) * 0x537);
  if ((five << 10 | rem) !== fmt) throw new Error('QR format information is damaged');
  if (five >> 3 !== 1) throw new Error('QR error correction level is not L');
  const mask = five & 7, masked = MASKS[mask];

  // walk the zigzag, unmask, collect codewords
  const cw = new Uint8Array(CODEWORDS), where = new Int32Array(N * N).fill(-2), modules = new Uint8Array(N * N);
  const bitOf = (k) => {              // interleaved codeword index -> position in the data stream
    if (k >= DATA) return -1;
    const b = k < SHORT_LEN * BLOCKS ? k % BLOCKS : SHORT + k - SHORT_LEN * BLOCKS;
    const i = k < SHORT_LEN * BLOCKS ? k / BLOCKS | 0 : SHORT_LEN;
    return (b * SHORT_LEN + Math.max(0, b - SHORT) + i) * 8;
  };
  let n = 0;
  for (let right = N - 1; right >= 1; right -= 2) {
    if (right === 6) right = 5;
    for (let v = 0; v < N; v++) for (let j = 0; j < 2; j++) {
      const x = right - j, y = (right + 1) & 2 ? v : N - 1 - v;
      modules[y * N + x] = dark(x, y);
      if (isFunction(x, y)) continue;
      const bit = modules[y * N + x] ^ masked(x, y), base = bitOf(n >> 3);
      cw[n >> 3] |= bit << (7 - (n & 7));
      where[y * N + x] = base < 0 ? -1 : base + (n & 7);
      n++;
    }
  }
  if (n !== CODEWORDS * 8) throw new Error('internal error: wrong module count');

  // undo the block interleaving (19 blocks of 118 data codewords, then 6 blocks of 119)
  const data = new Uint8Array(DATA);
  for (let k = 0; k < DATA; k++) data[bitOf(k) >> 3] = cw[k];
  if (data[0] >> 4 !== 4) throw new Error('QR code is not in byte mode');
  const len = (data[0] & 15) << 12 | data[1] << 4 | data[2] >> 4;
  if (len !== PAYLOAD) throw new Error(`expected ${PAYLOAD} bytes in the QR code, found ${len}`);
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) bytes[i] = (data[i + 2] & 15) << 4 | data[i + 3] >> 4;
  return { bytes, mask, where, modules, x0, y0, unit };
}

// Payload: 16-byte header, alphabet (UTF-8, empty means a-z), one float32 step per tensor,
// one float32 output scale, then the weights as offset-binary integers, most significant bit first.
function loadModel(bytes) {
  if (bytes.length !== PAYLOAD || bytes[0] !== 0x51 || bytes[1] !== 0x4E) throw new Error('this QR code does not hold a qrnet model');
  if (bytes[2] !== 1 || bytes[3] !== 1) throw new Error('unsupported qrnet format version');
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.length);
  const crc = crc32(bytes.subarray(16), crc32(bytes.subarray(0, 12)));
  if (crc !== view.getUint32(12, true)) throw new Error('checksum mismatch: the image was read incorrectly');
  const [bits, vocab, ctx, d] = bytes.subarray(4, 8), alphaLen = bytes[11];
  const alphabet = [...(alphaLen ? new TextDecoder().decode(bytes.subarray(16, 16 + alphaLen)) : 'abcdefghijklmnopqrstuvwxyz')];
  if (alphabet.length !== vocab - 1) throw new Error('alphabet does not match the vocabulary size');
  const shapes = [['emb', vocab, d], ['gru.input', 3 * d, d], ['gru.hidden', 3 * d, d]];
  let off = 16 + alphaLen, bit = (off + 4 * (shapes.length + 1)) * 8, params = 0;
  const w = {}, parts = [{ name: 'header', from: 0, to: 16 }, { name: 'alphabet', from: 16, to: off }, { name: 'scales', from: off, to: bit / 8 }];
  for (const [name, rows, cols] of shapes) {
    const step = view.getFloat32(off, true), t = new Float32Array(rows * cols), start = bit;
    off += 4;
    for (let i = 0; i < t.length; i++) {
      let v = 0;
      for (let b = 0; b < bits; b++, bit++) v = v << 1 | (bytes[bit >> 3] >> (7 - (bit & 7)) & 1);
      t[i] = (v - (1 << (bits - 1))) * step;
    }
    w[name] = t;
    params += t.length;
    parts.push({ name, rows, cols, fromBit: start, toBit: bit });
  }
  const used = Math.ceil(bit / 8);
  if (bits < 2 || used > PAYLOAD) throw new Error('model header is inconsistent');
  parts.push({ name: 'free', from: used, to: PAYLOAD });
  return { bits, vocab, ctx, d, alphabet, w, outScale: view.getFloat32(off, true), params, used, crc, parts };
}

// Next-token logits after the tokens `toks` (0 = start/end, i = alphabet[i - 1]).
// One GRU layer without biases; the output layer reuses the embedding matrix.
function logits(m, toks) {
  const { d, w } = m, E = w.emb, Wi = w['gru.input'], Wh = w['gru.hidden'];
  const sigmoid = (v) => 1 / (1 + Math.exp(-v));
  let h = new Float64Array(d);
  for (const tok of toks) {
    const gi = new Float64Array(3 * d), gh = new Float64Array(3 * d), next = new Float64Array(d);
    for (let o = 0; o < 3 * d; o++) {
      let a = 0, b = 0;
      for (let i = 0; i < d; i++) { a += Wi[o * d + i] * E[tok * d + i]; b += Wh[o * d + i] * h[i]; }
      gi[o] = a; gh[o] = b;
    }
    for (let i = 0; i < d; i++) {
      const r = sigmoid(gi[i] + gh[i]), z = sigmoid(gi[d + i] + gh[d + i]);
      const n = Math.tanh(gi[2 * d + i] + r * gh[2 * d + i]);
      next[i] = (1 - z) * n + z * h[i];
    }
    h = next;
  }
  let norm = 0;
  for (let i = 0; i < d; i++) norm += h[i] * h[i];
  norm = Math.sqrt(norm / d + 1e-6);
  const out = new Float64Array(m.vocab);
  for (let c = 0; c < m.vocab; c++) {
    let s = 0;
    for (let i = 0; i < d; i++) s += E[c * d + i] * (h[i] / norm);
    out[c] = m.outScale * s;
  }
  return out;
}

function mulberry32(a) {
  return () => {
    a = a + 0x6D2B79F5 | 0;
    let t = Math.imul(a ^ a >>> 15, 1 | a);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
}

// One word. Greedy when rnd is null, otherwise sampled at the given temperature.
function generate(m, rnd = null, temp = 1, prefix = '') {
  const toks = [0, ...[...prefix].map((c) => m.alphabet.indexOf(c) + 1)];
  while (toks.length < m.ctx) {
    const lg = logits(m, toks);
    let next = m.vocab - 1, max = Math.max(...lg);
    if (!rnd) next = lg.indexOf(max);
    else {
      const p = lg.map((v) => Math.exp((v - max) / temp));
      let r = rnd() * p.reduce((a, b) => a + b, 0), acc = 0;
      for (let i = 0; i < p.length; i++) { acc += p[i]; if (r < acc) { next = i; break; } }
    }
    if (next === 0) break;
    toks.push(next);
  }
  return toks.slice(1).map((t) => m.alphabet[t - 1]).join('');
}

// Fixed outputs used to check that Python, Node and the browser agree.
function selftest(m) {
  const rnd = mulberry32(1), samples = [];
  for (let i = 0; i < 30; i++) samples.push(generate(m, rnd, 1));
  const greedy = ['', ...m.alphabet].map((p) => generate(m, null, 1, p));
  return { crc32: m.crc.toString(16).padStart(8, '0'), params: m.params, used: m.used, greedy, samples };
}
// ---- core end ----

// Minimal PNG reader: 8-bit, non-interlaced, grey / grey+alpha / RGB / RGBA. Returns grey pixels.
function readPNG(buf) {
  if (buf.readUInt32BE(0) !== 0x89504E47 || buf.readUInt32BE(4) !== 0x0D0A1A0A) throw new Error('not a PNG file');
  let w = 0, h = 0, channels = 0;
  const idat = [];
  for (let p = 8; p < buf.length;) {
    const len = buf.readUInt32BE(p), type = buf.toString('latin1', p + 4, p + 8), body = buf.subarray(p + 8, p + 8 + len);
    if (crc32(buf.subarray(p + 4, p + 8 + len)) !== buf.readUInt32BE(p + 8 + len)) throw new Error(`PNG chunk ${type} is corrupt`);
    if (type === 'IHDR') {
      w = body.readUInt32BE(0); h = body.readUInt32BE(4);
      channels = { 0: 1, 2: 3, 4: 2, 6: 4 }[body[9]];
      if (body[8] !== 8 || !channels || body[12] !== 0) throw new Error('unsupported PNG: need 8-bit, non-interlaced, not palette');
    } else if (type === 'IDAT') idat.push(body);
    else if (type === 'IEND') break;
    p += 12 + len;
  }
  const raw = inflateSync(Buffer.concat(idat)), stride = w * channels, px = new Uint8Array(w * h);
  if (raw.length !== (stride + 1) * h) throw new Error('PNG data has the wrong size');
  let prev = new Uint8Array(stride);
  for (let y = 0; y < h; y++) {
    const filter = raw[y * (stride + 1)], line = raw.subarray(y * (stride + 1) + 1, (y + 1) * (stride + 1));
    for (let i = 0; i < stride; i++) {
      const a = i >= channels ? line[i - channels] : 0, b = prev[i], c = i >= channels ? prev[i - channels] : 0;
      let pred = 0;
      if (filter === 1) pred = a;
      else if (filter === 2) pred = b;
      else if (filter === 3) pred = (a + b) >> 1;
      else if (filter === 4) {
        const pa = Math.abs(b - c), pb = Math.abs(a - c), pc = Math.abs(a + b - 2 * c);
        pred = pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
      } else if (filter !== 0) throw new Error('bad PNG filter');
      line[i] = (line[i] + pred) & 255;
    }
    for (let x = 0; x < w; x++) {
      const i = x * channels;
      let g = channels < 3 ? line[i] : (line[i] * 299 + line[i + 1] * 587 + line[i + 2] * 114) / 1000;
      if (channels === 2 || channels === 4) { const al = line[i + channels - 1] / 255; g = g * al + 255 * (1 - al); }
      px[y * w + x] = g;
    }
    prev = line;
  }
  return { px, w, h };
}

function loadPNG(path) {
  const { px, w, h } = readPNG(readFileSync(path));
  const qr = decodeQR(px, w, h);
  return { qr, model: loadModel(qr.bytes) };
}

function main(argv) {
  const opt = { n: 20, temp: 0.8, prefix: '', check: '', seed: Date.now() >>> 0 };
  let file;
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--greedy' || a === '--info' || a === '--selftest') opt[a.slice(2)] = true;
    else if (a.startsWith('--') && a.slice(2) in opt) opt[a.slice(2)] = a === '--prefix' || a === '--check' ? argv[++i] : Number(argv[++i]);
    else if (!a.startsWith('--') && !file) file = a;
    else { console.error(`unknown argument: ${a}`); process.exit(2); }
  }
  if (!file || typeof opt.prefix !== 'string' || !(opt.temp > 0) || !(opt.n >= 0)) {
    console.error('usage: node qrnet.mjs model.png [--n 20] [--temp 0.8] [--prefix qu] [--seed 1] [--greedy] [--info] [--selftest] [--check metrics.json]');
    process.exit(2);
  }
  const { qr, model } = loadPNG(file);
  if ([...opt.prefix].some((c) => !model.alphabet.includes(c)) || [...opt.prefix].length >= model.ctx) {
    throw new Error(`--prefix must be shorter than ${model.ctx} characters from "${model.alphabet.join('')}"`);
  }
  if (opt.selftest) return console.log(JSON.stringify(selftest(model)));
  if (opt.check) {   // the 30 samples train.py wrote into metrics.json must come out of the image unchanged
    const want = JSON.parse(readFileSync(opt.check, 'utf8')).samples_seed1_temp1, got = selftest(model).samples;
    const same = want.filter((w, i) => w === got[i]).length;
    console.log(`${same}/${want.length} samples match the Python reference`);
    if (same !== want.length) process.exit(1);
    return;
  }
  if (opt.info) {
    console.log(`QR version 40-L, mask ${qr.mask}, ${PAYLOAD} payload bytes, CRC32 ${model.crc.toString(16).padStart(8, '0')} ok`);
    console.log(`GRU, hidden size ${model.d}, alphabet "${model.alphabet.join('')}", words up to ${model.ctx - 1} characters`);
    console.log(`${model.params} weights at ${model.bits} bits, ${model.used} bytes used, ${PAYLOAD - model.used} free`);
    return;
  }
  if (opt.greedy) return console.log(generate(model, null, 1, opt.prefix));
  const rnd = mulberry32(opt.seed);
  for (let i = 0; i < opt.n; i++) console.log(generate(model, rnd, opt.temp, opt.prefix));
}

export { crc32, isFunction, decodeQR, loadModel, logits, mulberry32, generate, selftest, readPNG, loadPNG, N, PAYLOAD };

if (process.argv[1] && realpathSync(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try { main(process.argv.slice(2)); } catch (e) { console.error(`qrnet: ${e.message}`); process.exit(1); }
}
