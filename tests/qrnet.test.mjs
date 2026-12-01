// node --test
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { deflateSync } from 'node:zlib';
import { execFileSync } from 'node:child_process';
import {
  crc32, isFunction, decodeQR, loadModel, logits, mulberry32, generate, selftest, readPNG, loadPNG, N, PAYLOAD,
} from '../qrnet.mjs';

const root = new URL('..', import.meta.url);
const file = (name) => new URL(name, root);
const png = readFileSync(file('model.png'));
const bin = new Uint8Array(readFileSync(file('model.bin')));
const expected = JSON.parse(readFileSync(file('tests/expected.json'), 'utf8'));
const image = readPNG(png);

// Encode a PNG the slow way, using a different filter on every row, to exercise the reader.
function makePNG(w, h, channels, pixels) {
  const type = { 1: 0, 2: 4, 3: 2, 4: 6 }[channels], stride = w * channels;
  const raw = Buffer.alloc((stride + 1) * h);
  for (let y = 0; y < h; y++) {
    const filter = y % 5;
    raw[y * (stride + 1)] = filter;
    for (let i = 0; i < stride; i++) {
      const at = (yy, ii) => (yy < 0 || ii < 0 ? 0 : pixels[yy * stride + ii]);
      const a = at(y, i - channels), b = at(y - 1, i), c = at(y - 1, i - channels);
      const pa = Math.abs(b - c), pb = Math.abs(a - c), pc = Math.abs(a + b - 2 * c);
      const pred = [0, a, b, (a + b) >> 1, pa <= pb && pa <= pc ? a : pb <= pc ? b : c][filter];
      raw[y * (stride + 1) + 1 + i] = (pixels[y * stride + i] - pred) & 255;
    }
  }
  const chunk = (name, body) => {
    const out = Buffer.alloc(12 + body.length);
    out.writeUInt32BE(body.length, 0);
    out.write(name, 4, 'latin1');
    body.copy(out, 8);
    out.writeUInt32BE(crc32(out.subarray(4, 8 + body.length)), 8 + body.length);
    return out;
  };
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(w, 0); ihdr.writeUInt32BE(h, 4); ihdr[8] = 8; ihdr[9] = type;
  const z = deflateSync(raw), half = z.length >> 1;   // two IDAT chunks on purpose
  return Buffer.concat([Buffer.from([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]), chunk('IHDR', ihdr),
    chunk('IDAT', z.subarray(0, half)), chunk('IDAT', z.subarray(half)), chunk('IEND', Buffer.alloc(0))]);
}

// Nearest-neighbour resize of the grey QR image.
function resize(src, w, h, w2, h2) {
  const out = new Uint8Array(w2 * h2);
  for (let y = 0; y < h2; y++) for (let x = 0; x < w2; x++) out[y * w2 + x] = src[Math.floor((y + 0.5) * h / h2) * w + Math.floor((x + 0.5) * w / w2)];
  return out;
}

test('crc32 matches the standard check value', () => {
  assert.equal(crc32(Buffer.from('123456789')), 0xCBF43926);
});

test('PNG reader: model.png is 8-bit grey, 740x740, only black and white', () => {
  assert.equal(png[24], 8);
  assert.equal(png[25], 0);
  assert.equal(image.w, (N + 8) * 4);
  assert.equal(image.h, (N + 8) * 4);
  assert.ok(image.px.every((v) => v === 0 || v === 255));
});

test('PNG reader: all five filters, grey / grey+alpha / RGB / RGBA, split IDAT', () => {
  const rnd = mulberry32(7), w = 23, h = 17;
  for (const channels of [1, 2, 3, 4]) {
    const pixels = Uint8Array.from({ length: w * h * channels }, () => rnd() * 256 | 0);
    if (channels === 2 || channels === 4) for (let i = channels - 1; i < pixels.length; i += channels) pixels[i] = 255;
    const got = readPNG(makePNG(w, h, channels, pixels));
    assert.equal(got.w, w);
    assert.equal(got.h, h);
    for (let i = 0; i < w * h; i++) {
      const p = pixels.subarray(i * channels);
      const want = channels < 3 ? p[0] : Math.floor((p[0] * 299 + p[1] * 587 + p[2] * 114) / 1000);
      assert.equal(got.px[i], want);
    }
  }
});

test('PNG reader rejects corrupt and unsupported files', () => {
  const bad = Buffer.from(png);
  bad[60] ^= 1;
  assert.throws(() => readPNG(bad), /corrupt/);
  assert.throws(() => readPNG(Buffer.from('definitely not a png file')), /not a PNG/);
});

test('QR reader: function pattern map leaves exactly 3706 codewords', () => {
  let free = 0;
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) if (!isFunction(x, y)) free++;
  assert.equal(free, 3706 * 8);
});

test('QR reader: bytes read from model.png equal model.bin', () => {
  const qr = decodeQR(image.px, image.w, image.h);
  assert.equal(qr.bytes.length, PAYLOAD);
  assert.deepEqual(qr.bytes, bin);
  let data = 0, ec = 0;
  for (const v of qr.where) { if (v >= 0) data++; else if (v === -1) ec++; }
  assert.equal(data, 2956 * 8);
  assert.equal(ec, 750 * 8);
  assert.equal(new Set(qr.where.filter((v) => v >= 0)).size, 2956 * 8);
});

test('QR reader: works at other scales and offsets', () => {
  for (const side of [185, 370, 555, 1000]) {
    const px = resize(image.px, image.w, image.h, side, side);
    assert.deepEqual(decodeQR(px, side, side).bytes, bin, `side ${side}`);
  }
  const w = 900, h = 800, px = new Uint8Array(w * h).fill(255);
  for (let y = 0; y < image.h; y++) px.set(image.px.subarray(y * image.w, (y + 1) * image.w), (y + 31) * w + 97);
  assert.deepEqual(decodeQR(px, w, h).bytes, bin);
});

test('QR reader: rejects things that are not a clean version 40-L code', () => {
  assert.throws(() => decodeQR(new Uint8Array(100 * 100).fill(255), 100, 100), /no square QR/);
  const noise = Uint8Array.from({ length: 400 * 400 }, (_, i) => (i * 2654435761 >>> 24));
  assert.throws(() => decodeQR(noise, 400, 400));
  const px = Uint8Array.from(image.px);            // flip one format-information module at (8, 2)
  for (let y = 0; y < 4; y++) for (let x = 0; x < 4; x++) px[((4 + 2) * 4 + y) * image.w + (4 + 8) * 4 + x] ^= 255;
  assert.throws(() => decodeQR(px, image.w, image.h), /format information/);
});

test('model loader: header, checksum, size', () => {
  const m = loadModel(bin);
  assert.equal(m.vocab, m.alphabet.length + 1);
  assert.equal(m.crc.toString(16).padStart(8, '0'), expected.crc32);
  assert.equal(m.params, expected.params);
  assert.equal(m.used, expected.used);
  assert.ok(m.used <= PAYLOAD);
  const tensors = m.parts.filter((p) => p.rows);
  assert.equal(tensors.reduce((a, p) => a + p.toBit - p.fromBit, 0), m.params * m.bits);
  assert.equal(tensors[0].fromBit, m.parts[2].to * 8);
  assert.equal(m.parts.at(-1).to, PAYLOAD);
  const broken = Uint8Array.from(bin);
  broken[1000] ^= 4;
  assert.throws(() => loadModel(broken), /checksum/);
  assert.throws(() => loadModel(bin.subarray(1)), /does not hold/);
});

test('inference: logits are finite and generation is deterministic', () => {
  const m = loadModel(bin);
  const lg = logits(m, [0, 3, 1]);
  assert.equal(lg.length, m.vocab);
  assert.ok(lg.every(Number.isFinite));
  const a = generate(m, mulberry32(5), 0.9), b = generate(m, mulberry32(5), 0.9);
  assert.equal(a, b);
  assert.ok([...a].length < m.ctx && [...a].every((c) => m.alphabet.includes(c)));
  const two = m.alphabet.slice(0, 2).join(''), full = m.alphabet[0].repeat(m.ctx - 1);
  assert.ok(generate(m, mulberry32(5), 0.9, two).startsWith(two));
  assert.equal(generate(m, null, 1, full), full);
});

test('inference: same output as the Python reference (tests/expected.json)', () => {
  const got = selftest(loadPNG(file('model.png')).model);
  assert.deepEqual(got, expected);
});

test('CLI prints words', () => {
  const run = (...args) => execFileSync(process.execPath, [file('qrnet.mjs').pathname, file('model.png').pathname, ...args], { encoding: 'utf8' });
  const out = run('--n', '5', '--temp', '1', '--seed', '1').trim().split('\n');
  assert.deepEqual(out, expected.samples.slice(0, 5));
  assert.equal(run('--greedy').trim(), expected.greedy[0]);
  assert.match(run('--info'), /QR version 40-L/);
});

test('index.html carries the same core code and the same image', () => {
  const html = readFileSync(file('index.html'), 'utf8'), js = readFileSync(file('qrnet.mjs'), 'utf8');
  const core = (s) => s.slice(s.indexOf('// ---- core begin ----'), s.indexOf('// ---- core end ----'));
  assert.ok(core(js).length > 1000);
  assert.equal(core(html), core(js), 'copy the core block from qrnet.mjs into index.html');
  const uri = html.match(/<!--QR--><img id="qr" alt="QR code" src="data:image\/png;base64,([^"]+)">/);
  assert.ok(uri, 'index.html has no embedded QR code');
  assert.deepEqual(Buffer.from(uri[1], 'base64'), png, 'run train.py or re-embed model.png');
});

test('the skill folder bundles the current scripts', () => {
  for (const name of ['train.py', 'qrnet.mjs', 'index.html', 'requirements.txt']) {
    assert.deepEqual(readFileSync(file(`skills/qrnet/scripts/${name}`)), readFileSync(file(name)), `run ./build-skill.sh (${name} differs)`);
  }
});
