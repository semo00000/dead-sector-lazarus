import {
  NN_ENCODER_SIZE,
  NN_GRU_HIDDEN_SIZE,
  NN_HEAD_HIDDEN_SIZE,
  NN_INPUT_SIZE,
  NN_OUTPUT_SIZE,
  type NeuralActivations,
  type NeuralNetJSON,
} from './types';

// ============================================================================
// Exact Flat Parameter Packing (1:1 parity with gpu_trainer/model.py)
// ============================================================================
// Buffer layout (total 116,812 floats = 128 obs-norm + 116,684 trainable params):
//   0..64          : obsMean   [64]
//   64..128        : obsInvStd [64]
//   128..8320      : enc_w     [128, 64]   (8,192)
//   8320..8448     : enc_b     [128]       (128)
//   8448..8576     : ln_w      [128]       (128)
//   8576..8704     : ln_b      [128]       (128)
//   8704..57856    : gru_w_ih  [384, 128]  (49,152)  PyTorch gate order [r, z, n]
//   57856..58240   : gru_b_ih  [384]       (384)
//   58240..107392  : gru_w_hh  [384, 128]  (49,152)
//   107392..107776 : gru_b_hh  [384]       (384)
//   107776..115968 : head1_w   [64, 128]   (8,192)
//   115968..116032 : head1_b   [64]        (64)
//   116032..116800 : head2_w   [12, 64]    (768)
//   116800..116812 : head2_b   [12]        (12)

const OBS_MEAN_SIZE = NN_INPUT_SIZE;
const OBS_INVSTD_SIZE = NN_INPUT_SIZE;
const ENC_W_SIZE = NN_ENCODER_SIZE * NN_INPUT_SIZE;
const ENC_B_SIZE = NN_ENCODER_SIZE;
const LN_W_SIZE = NN_ENCODER_SIZE;
const LN_B_SIZE = NN_ENCODER_SIZE;
const GRU_GATES = 3 * NN_GRU_HIDDEN_SIZE; // 384
const GRU_WIH_SIZE = GRU_GATES * NN_ENCODER_SIZE;
const GRU_BIH_SIZE = GRU_GATES;
const GRU_WHH_SIZE = GRU_GATES * NN_GRU_HIDDEN_SIZE;
const GRU_BHH_SIZE = GRU_GATES;
const HEAD1_W_SIZE = NN_HEAD_HIDDEN_SIZE * NN_GRU_HIDDEN_SIZE;
const HEAD1_B_SIZE = NN_HEAD_HIDDEN_SIZE;
const HEAD2_W_SIZE = NN_OUTPUT_SIZE * NN_HEAD_HIDDEN_SIZE;
const HEAD2_B_SIZE = NN_OUTPUT_SIZE;

const OBS_MEAN_OFF = 0;
const OBS_INVSTD_OFF = OBS_MEAN_OFF + OBS_MEAN_SIZE; // 64
const TRAINABLE_START_OFF = OBS_INVSTD_OFF + OBS_INVSTD_SIZE; // 128

const ENC_W_OFF = TRAINABLE_START_OFF;
const ENC_B_OFF = ENC_W_OFF + ENC_W_SIZE;
const LN_W_OFF = ENC_B_OFF + ENC_B_SIZE;
const LN_B_OFF = LN_W_OFF + LN_W_SIZE;
const GRU_WIH_OFF = LN_B_OFF + LN_B_SIZE;
const GRU_BIH_OFF = GRU_WIH_OFF + GRU_WIH_SIZE;
const GRU_WHH_OFF = GRU_BIH_OFF + GRU_BIH_SIZE;
const GRU_BHH_OFF = GRU_WHH_OFF + GRU_WHH_SIZE;
const HEAD1_W_OFF = GRU_BHH_OFF + GRU_BHH_SIZE;
const HEAD1_B_OFF = HEAD1_W_OFF + HEAD1_W_SIZE;
const HEAD2_W_OFF = HEAD1_B_OFF + HEAD1_B_SIZE;
const HEAD2_B_OFF = HEAD2_W_OFF + HEAD2_W_SIZE;

export const TOTAL_BUFFER_FLOATS = HEAD2_B_OFF + HEAD2_B_SIZE; // 116,812
export const TOTAL_TRAINABLE_PARAMS = TOTAL_BUFFER_FLOATS - TRAINABLE_START_OFF; // 116,684

const LAYER_NORM_EPS = 1e-5;
const OBS_NORM_CLIP = 5.0;
const WEIGHT_CLAMP = 8.0;

function clampWeight(v: number): number {
  return v < -WEIGHT_CLAMP ? -WEIGHT_CLAMP : v > WEIGHT_CLAMP ? WEIGHT_CLAMP : v;
}

function gaussianRandom(rng: () => number): number {
  let u1 = rng();
  while (u1 <= 1e-12) u1 = rng();
  const u2 = rng();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

// ============================================================================
// Pure IEEE-754 Float16 <-> Float32 + Base64 Codec (Browser + Node, zero deps)
// ============================================================================

const F32_SCRATCH = new Float32Array(1);
const U32_SCRATCH = new Uint32Array(F32_SCRATCH.buffer);

export function float16ToFloat32(h: number): number {
  const s = (h & 0x8000) << 16;
  const exp = (h >> 10) & 0x1f;
  const frac = h & 0x03ff;

  let bits: number;
  if (exp === 0) {
    if (frac === 0) {
      bits = s;
    } else {
      // Subnormal half -> normalized float32
      let e = -1;
      let f = frac;
      while ((f & 0x0400) === 0) {
        f <<= 1;
        e--;
      }
      f &= 0x03ff;
      bits = s | ((127 - 14 + e) << 23) | (f << 13);
    }
  } else if (exp === 31) {
    bits = s | 0x7f800000 | (frac << 13);
  } else {
    bits = s | ((exp - 15 + 127) << 23) | (frac << 13);
  }

  U32_SCRATCH[0] = bits >>> 0;
  return F32_SCRATCH[0];
}

export function float32ToFloat16(val: number): number {
  F32_SCRATCH[0] = val;
  const x = U32_SCRATCH[0];
  const sign = (x >>> 16) & 0x8000;
  const exp = ((x >>> 23) & 0xff) - 127;
  const frac = x & 0x007fffff;

  if (exp === 128) {
    // Inf or NaN
    return sign | 0x7c00 | (frac ? 0x0200 : 0);
  }
  if (exp > 15) {
    // Clamp overflow to max finite f16 (65504)
    return sign | 0x7bff;
  }
  if (exp >= -14) {
    // Normal f16 with round-to-nearest-even
    const hExp = exp + 15;
    const roundBit = (frac >>> 12) & 1;
    const sticky = (frac & 0xfff) !== 0 ? 1 : 0;
    let hFrac = frac >>> 13;
    if (roundBit && (sticky || (hFrac & 1))) {
      hFrac++;
      if (hFrac === 0x400) {
        hFrac = 0;
        if (hExp + 1 > 30) return sign | 0x7bff;
        return sign | ((hExp + 1) << 10);
      }
    }
    return sign | (hExp << 10) | hFrac;
  }
  if (exp >= -24) {
    // Subnormal f16
    const shift = -14 - exp;
    const mant = (0x00800000 | frac) >>> (shift + 13);
    return sign | mant;
  }
  return sign;
}

const B64_CHARS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
const B64_LOOKUP = new Uint8Array(128);
B64_LOOKUP.fill(255);
for (let i = 0; i < B64_CHARS.length; i++) {
  B64_LOOKUP[B64_CHARS.charCodeAt(i)] = i;
}

export function encodeFloat32AsF16Base64(data: Float32Array): string {
  const n = data.length;
  const bytes = new Uint8Array(n * 2);
  for (let i = 0; i < n; i++) {
    const h = float32ToFloat16(data[i]);
    bytes[i * 2] = h & 0xff;
    bytes[i * 2 + 1] = (h >>> 8) & 0xff;
  }

  const chunks: string[] = [];
  const len = bytes.length;
  let i = 0;
  while (i < len) {
    const end = Math.min(i + 12288, len); // multiple of 3 bytes
    let str = '';
    for (; i + 2 < end; i += 3) {
      const n24 = (bytes[i] << 16) | (bytes[i + 1] << 8) | bytes[i + 2];
      str +=
        B64_CHARS[(n24 >>> 18) & 63] +
        B64_CHARS[(n24 >>> 12) & 63] +
        B64_CHARS[(n24 >>> 6) & 63] +
        B64_CHARS[n24 & 63];
    }
    chunks.push(str);
    if (end === len) break;
  }

  const rem = len - i;
  if (rem === 1) {
    const n8 = bytes[i];
    chunks.push(B64_CHARS[(n8 >>> 2) & 63] + B64_CHARS[(n8 << 4) & 63] + '==');
  } else if (rem === 2) {
    const n16 = (bytes[i] << 8) | bytes[i + 1];
    chunks.push(
      B64_CHARS[(n16 >>> 10) & 63] +
        B64_CHARS[(n16 >>> 4) & 63] +
        B64_CHARS[(n16 << 2) & 63] +
        '='
    );
  }
  return chunks.join('');
}

export function decodeF16Base64ToFloat32(b64: string, expectedFloats: number): Float32Array {
  const expectedBytes = expectedFloats * 2;
  const bytes = new Uint8Array(expectedBytes);
  let bytePos = 0;
  let buf = 0;
  let bits = 0;

  for (let i = 0; i < b64.length; i++) {
    const code = b64.charCodeAt(i);
    if (code === 61 /* '=' */) break;
    if (code >= 128) continue;
    const val = B64_LOOKUP[code];
    if (val === 255) continue;
    buf = (buf << 6) | val;
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      if (bytePos < expectedBytes) {
        bytes[bytePos++] = (buf >>> bits) & 0xff;
      }
    }
  }

  if (bytePos !== expectedBytes) {
    throw new Error(
      `Float16 base64 weight length mismatch: expected ${expectedBytes} bytes (${expectedFloats} floats), decoded ${bytePos}`
    );
  }

  const out = new Float32Array(expectedFloats);
  for (let i = 0; i < expectedFloats; i++) {
    const h = bytes[i * 2] | (bytes[i * 2 + 1] << 8);
    out[i] = float16ToFloat32(h);
  }
  return out;
}

/**
 * Returns the exact number of trainable Float32 policy parameters (116,684).
 */
export function getTotalParamCount(): number {
  return TOTAL_TRAINABLE_PARAMS;
}

export interface NeuralWeightViews {
  encW: Float32Array;
  gruWih: Float32Array;
  head1W: Float32Array;
  head2W: Float32Array;
}

/**
 * High-performance, zero-allocation GRU Recurrent Policy Network for Project Lazarus.
 *
 * Architecture (116,684 trainable Float32 weights):
 *   Obs(64) -> ObsNorm -> Linear(128) + LayerNorm(128) + SiLU
 *          -> GRU(128)
 *          -> Linear(64) + SiLU
 *          -> Linear(12) [0..3: tanh continuous, 4..11: sigmoid discrete]
 *
 * Runs < 0.2ms/tick in V8 JIT with zero heap allocations during forward().
 */
export class NeuralNet {
  readonly buffer: Float32Array;
  /** Zero-copy view of the 116,684 trainable policy weights (excluding obs norm stats) */
  readonly params: Float32Array;
  /** Live 128-dim GRU recurrent hidden state */
  readonly recurrent: Float32Array;
  readonly lastActivations: NeuralActivations;

  // Zero-copy views into `buffer`
  private readonly obsMean: Float32Array;
  private readonly obsInvStd: Float32Array;
  private readonly encW: Float32Array;
  private readonly encB: Float32Array;
  private readonly lnW: Float32Array;
  private readonly lnB: Float32Array;
  private readonly gruWih: Float32Array;
  private readonly gruBih: Float32Array;
  private readonly gruWhh: Float32Array;
  private readonly gruBhh: Float32Array;
  private readonly head1W: Float32Array;
  private readonly head1B: Float32Array;
  private readonly head2W: Float32Array;
  private readonly head2B: Float32Array;

  // Pre-allocated scratch buffers for zero-GC forward()
  private readonly normObs: Float32Array;
  private readonly preEnc: Float32Array;
  private readonly gi: Float32Array;
  private readonly gh: Float32Array;

  constructor(buffer?: Float32Array | number[]) {
    this.buffer = new Float32Array(TOTAL_BUFFER_FLOATS);
    if (buffer !== undefined) {
      if (buffer.length !== TOTAL_BUFFER_FLOATS) {
        throw new Error(
          `NeuralNet buffer length mismatch: expected ${TOTAL_BUFFER_FLOATS}, got ${buffer.length}`
        );
      }
      this.buffer.set(buffer);
    } else {
      // Identity obs normalization by default
      this.buffer.fill(1.0, OBS_INVSTD_OFF, OBS_INVSTD_OFF + OBS_INVSTD_SIZE);
      this.buffer.fill(1.0, LN_W_OFF, LN_W_OFF + LN_W_SIZE);
    }

    this.params = this.buffer.subarray(TRAINABLE_START_OFF, TOTAL_BUFFER_FLOATS);

    this.obsMean = this.buffer.subarray(OBS_MEAN_OFF, OBS_MEAN_OFF + OBS_MEAN_SIZE);
    this.obsInvStd = this.buffer.subarray(OBS_INVSTD_OFF, OBS_INVSTD_OFF + OBS_INVSTD_SIZE);
    this.encW = this.buffer.subarray(ENC_W_OFF, ENC_W_OFF + ENC_W_SIZE);
    this.encB = this.buffer.subarray(ENC_B_OFF, ENC_B_OFF + ENC_B_SIZE);
    this.lnW = this.buffer.subarray(LN_W_OFF, LN_W_OFF + LN_W_SIZE);
    this.lnB = this.buffer.subarray(LN_B_OFF, LN_B_OFF + LN_B_SIZE);
    this.gruWih = this.buffer.subarray(GRU_WIH_OFF, GRU_WIH_OFF + GRU_WIH_SIZE);
    this.gruBih = this.buffer.subarray(GRU_BIH_OFF, GRU_BIH_OFF + GRU_BIH_SIZE);
    this.gruWhh = this.buffer.subarray(GRU_WHH_OFF, GRU_WHH_OFF + GRU_WHH_SIZE);
    this.gruBhh = this.buffer.subarray(GRU_BHH_OFF, GRU_BHH_OFF + GRU_BHH_SIZE);
    this.head1W = this.buffer.subarray(HEAD1_W_OFF, HEAD1_W_OFF + HEAD1_W_SIZE);
    this.head1B = this.buffer.subarray(HEAD1_B_OFF, HEAD1_B_OFF + HEAD1_B_SIZE);
    this.head2W = this.buffer.subarray(HEAD2_W_OFF, HEAD2_W_OFF + HEAD2_W_SIZE);
    this.head2B = this.buffer.subarray(HEAD2_B_OFF, HEAD2_B_OFF + HEAD2_B_SIZE);

    this.recurrent = new Float32Array(NN_GRU_HIDDEN_SIZE);
    this.normObs = new Float32Array(NN_INPUT_SIZE);
    this.preEnc = new Float32Array(NN_ENCODER_SIZE);
    this.gi = new Float32Array(GRU_GATES);
    this.gh = new Float32Array(GRU_GATES);

    this.lastActivations = {
      inputs: new Float32Array(NN_INPUT_SIZE),
      encoder: new Float32Array(NN_ENCODER_SIZE),
      gruHidden: this.recurrent,
      headHidden: new Float32Array(NN_HEAD_HIDDEN_SIZE),
      outputs: new Float32Array(NN_OUTPUT_SIZE),
    };
  }

  /**
   * Creates a freshly initialized GRU policy network with orthogonal-like scaled uniform weights.
   */
  static createRandom(rng: () => number = Math.random): NeuralNet {
    const buf = new Float32Array(TOTAL_BUFFER_FLOATS);
    // Identity obs norm & LayerNorm scale = 1
    buf.fill(0.0, OBS_MEAN_OFF, OBS_MEAN_OFF + OBS_MEAN_SIZE);
    buf.fill(1.0, OBS_INVSTD_OFF, OBS_INVSTD_OFF + OBS_INVSTD_SIZE);
    buf.fill(1.0, LN_W_OFF, LN_W_OFF + LN_W_SIZE);

    const fillUniform = (off: number, len: number, lim: number) => {
      for (let i = 0; i < len; i++) {
        buf[off + i] = (rng() * 2 - 1) * lim;
      }
    };

    fillUniform(ENC_W_OFF, ENC_W_SIZE, Math.sqrt(6.0 / (NN_INPUT_SIZE + NN_ENCODER_SIZE)));
    fillUniform(GRU_WIH_OFF, GRU_WIH_SIZE, Math.sqrt(1.0 / NN_GRU_HIDDEN_SIZE));
    fillUniform(GRU_WHH_OFF, GRU_WHH_SIZE, Math.sqrt(1.0 / NN_GRU_HIDDEN_SIZE));
    fillUniform(HEAD1_W_OFF, HEAD1_W_SIZE, Math.sqrt(6.0 / (NN_GRU_HIDDEN_SIZE + NN_HEAD_HIDDEN_SIZE)));
    fillUniform(HEAD2_W_OFF, HEAD2_W_SIZE, 0.05);

    // Mild negative discrete biases so untrained networks don't spam grenades/reload/switch
    const discInitBias = [-0.4, -0.5, -1.0, -1.4, -1.2, -0.9, -2.0, -2.0];
    for (let i = 0; i < 8; i++) {
      buf[HEAD2_B_OFF + 4 + i] = discInitBias[i];
    }

    return new NeuralNet(buf);
  }

  /**
   * Deserializes a saved Float16 base64 NeuralNetJSON checkpoint and validates dimensions.
   */
  static fromJSON(json: NeuralNetJSON): NeuralNet {
    if (
      json.architecture !== 'gru_v2' ||
      json.inputSize !== NN_INPUT_SIZE ||
      json.encoderSize !== NN_ENCODER_SIZE ||
      json.gruHiddenSize !== NN_GRU_HIDDEN_SIZE ||
      json.headHiddenSize !== NN_HEAD_HIDDEN_SIZE ||
      json.outputSize !== NN_OUTPUT_SIZE
    ) {
      throw new Error(
        `NeuralNetJSON architecture mismatch: expected gru_v2 (${NN_INPUT_SIZE}->${NN_ENCODER_SIZE}->GRU(${NN_GRU_HIDDEN_SIZE})->${NN_HEAD_HIDDEN_SIZE}->${NN_OUTPUT_SIZE}), ` +
          `got ${json.architecture} (${json.inputSize}->${json.encoderSize}->GRU(${json.gruHiddenSize})->${json.headHiddenSize}->${json.outputSize})`
      );
    }
    const buf = decodeF16Base64ToFloat32(json.weightsF16B64, TOTAL_BUFFER_FLOATS);
    return new NeuralNet(buf);
  }

  /**
   * Serializes the network into a compact Float16 base64 NeuralNetJSON checkpoint.
   */
  toJSON(
    meta: Omit<
      NeuralNetJSON,
      | 'architecture'
      | 'inputSize'
      | 'encoderSize'
      | 'gruHiddenSize'
      | 'headHiddenSize'
      | 'outputSize'
      | 'weightsF16B64'
    >
  ): NeuralNetJSON {
    return {
      ...meta,
      architecture: 'gru_v2',
      inputSize: NN_INPUT_SIZE,
      encoderSize: NN_ENCODER_SIZE,
      gruHiddenSize: NN_GRU_HIDDEN_SIZE,
      headHiddenSize: NN_HEAD_HIDDEN_SIZE,
      outputSize: NN_OUTPUT_SIZE,
      weightsF16B64: encodeFloat32AsF16Base64(this.buffer),
    };
  }

  /**
   * Clears GRU hidden state and cached activations before starting a fresh episode.
   */
  resetMemory(): void {
    this.recurrent.fill(0);
    this.lastActivations.inputs.fill(0);
    this.lastActivations.encoder.fill(0);
    this.lastActivations.headHidden.fill(0);
    this.lastActivations.outputs.fill(0);
  }

  /**
   * Runs one recurrent GRU policy forward pass with ZERO heap allocations.
   * Exact 1:1 parity with PyTorch `LazarusGRU` in `gpu_trainer/model.py`.
   */
  forward(inputs: Float32Array): Float32Array {
    const inAct = this.lastActivations.inputs;
    const x = this.normObs;
    const meanArr = this.obsMean;
    const invStdArr = this.obsInvStd;

    // 1. Copy & normalize 64 observations (clamped to [-5, 5])
    for (let i = 0; i < NN_INPUT_SIZE; i++) {
      const raw = inputs[i];
      inAct[i] = raw;
      let v = (raw - meanArr[i]) * invStdArr[i];
      if (v > OBS_NORM_CLIP) v = OBS_NORM_CLIP;
      else if (v < -OBS_NORM_CLIP) v = -OBS_NORM_CLIP;
      x[i] = v;
    }

    // 2. Encoder: Linear(64 -> 128)
    const encW = this.encW;
    const encB = this.encB;
    const pre = this.preEnc;
    let sumMean = 0.0;
    for (let j = 0; j < NN_ENCODER_SIZE; j++) {
      let s = encB[j];
      const row = j * NN_INPUT_SIZE;
      for (let i = 0; i < NN_INPUT_SIZE; i += 8) {
        const r = row + i;
        s +=
          encW[r] * x[i] +
          encW[r + 1] * x[i + 1] +
          encW[r + 2] * x[i + 2] +
          encW[r + 3] * x[i + 3] +
          encW[r + 4] * x[i + 4] +
          encW[r + 5] * x[i + 5] +
          encW[r + 6] * x[i + 6] +
          encW[r + 7] * x[i + 7];
      }
      pre[j] = s;
      sumMean += s;
    }

    // LayerNorm(128) + SiLU
    const mu = sumMean / NN_ENCODER_SIZE;
    let sumVar = 0.0;
    for (let j = 0; j < NN_ENCODER_SIZE; j++) {
      const d = pre[j] - mu;
      sumVar += d * d;
    }
    const invStd = 1.0 / Math.sqrt(sumVar / NN_ENCODER_SIZE + LAYER_NORM_EPS);
    const lnW = this.lnW;
    const lnB = this.lnB;
    const enc = this.lastActivations.encoder;
    for (let j = 0; j < NN_ENCODER_SIZE; j++) {
      const n = (pre[j] - mu) * invStd * lnW[j] + lnB[j];
      enc[j] = n / (1.0 + Math.exp(-n));
    }

    // 3. GRU(128 -> 128): gi = W_ih @ enc + b_ih, gh = W_hh @ h + b_hh
    const h = this.recurrent;
    const gi = this.gi;
    const gh = this.gh;
    const wih = this.gruWih;
    const bih = this.gruBih;
    const whh = this.gruWhh;
    const bhh = this.gruBhh;

    for (let k = 0; k < GRU_GATES; k++) {
      let si = bih[k];
      let sh = bhh[k];
      const row = k * NN_ENCODER_SIZE;
      for (let i = 0; i < NN_ENCODER_SIZE; i += 8) {
        const r = row + i;
        si +=
          wih[r] * enc[i] +
          wih[r + 1] * enc[i + 1] +
          wih[r + 2] * enc[i + 2] +
          wih[r + 3] * enc[i + 3] +
          wih[r + 4] * enc[i + 4] +
          wih[r + 5] * enc[i + 5] +
          wih[r + 6] * enc[i + 6] +
          wih[r + 7] * enc[i + 7];
        sh +=
          whh[r] * h[i] +
          whh[r + 1] * h[i + 1] +
          whh[r + 2] * h[i + 2] +
          whh[r + 3] * h[i + 3] +
          whh[r + 4] * h[i + 4] +
          whh[r + 5] * h[i + 5] +
          whh[r + 6] * h[i + 6] +
          whh[r + 7] * h[i + 7];
      }
      gi[k] = si;
      gh[k] = sh;
    }

    const H = NN_GRU_HIDDEN_SIZE;
    const H2 = H * 2;
    for (let j = 0; j < H; j++) {
      const rGate = 1.0 / (1.0 + Math.exp(-(gi[j] + gh[j])));
      const zGate = 1.0 / (1.0 + Math.exp(-(gi[H + j] + gh[H + j])));
      const nGate = Math.tanh(gi[H2 + j] + rGate * gh[H2 + j]);
      h[j] = (1.0 - zGate) * nGate + zGate * h[j];
    }

    // 4. Policy Head 1: Linear(128 -> 64) + SiLU
    const h1W = this.head1W;
    const h1B = this.head1B;
    const head1 = this.lastActivations.headHidden;
    for (let j = 0; j < NN_HEAD_HIDDEN_SIZE; j++) {
      let s = h1B[j];
      const row = j * H;
      for (let i = 0; i < H; i += 8) {
        const r = row + i;
        s +=
          h1W[r] * h[i] +
          h1W[r + 1] * h[i + 1] +
          h1W[r + 2] * h[i + 2] +
          h1W[r + 3] * h[i + 3] +
          h1W[r + 4] * h[i + 4] +
          h1W[r + 5] * h[i + 5] +
          h1W[r + 6] * h[i + 6] +
          h1W[r + 7] * h[i + 7];
      }
      head1[j] = s / (1.0 + Math.exp(-s));
    }

    // 5. Policy Head 2: Linear(64 -> 12), [0..3]: tanh, [4..11]: sigmoid
    const h2W = this.head2W;
    const h2B = this.head2B;
    const out = this.lastActivations.outputs;

    for (let j = 0; j < 4; j++) {
      let s = h2B[j];
      const row = j * NN_HEAD_HIDDEN_SIZE;
      for (let i = 0; i < NN_HEAD_HIDDEN_SIZE; i += 8) {
        const r = row + i;
        s +=
          h2W[r] * head1[i] +
          h2W[r + 1] * head1[i + 1] +
          h2W[r + 2] * head1[i + 2] +
          h2W[r + 3] * head1[i + 3] +
          h2W[r + 4] * head1[i + 4] +
          h2W[r + 5] * head1[i + 5] +
          h2W[r + 6] * head1[i + 6] +
          h2W[r + 7] * head1[i + 7];
      }
      out[j] = Math.tanh(s);
    }

    for (let j = 4; j < NN_OUTPUT_SIZE; j++) {
      let s = h2B[j];
      const row = j * NN_HEAD_HIDDEN_SIZE;
      for (let i = 0; i < NN_HEAD_HIDDEN_SIZE; i += 8) {
        const r = row + i;
        s +=
          h2W[r] * head1[i] +
          h2W[r + 1] * head1[i + 1] +
          h2W[r + 2] * head1[i + 2] +
          h2W[r + 3] * head1[i + 3] +
          h2W[r + 4] * head1[i + 4] +
          h2W[r + 5] * head1[i + 5] +
          h2W[r + 6] * head1[i + 6] +
          h2W[r + 7] * head1[i + 7];
      }
      out[j] = 1.0 / (1.0 + Math.exp(-s));
    }

    return out;
  }

  /**
   * Returns a deep copy of this network with freshly reset GRU hidden state.
   */
  clone(): NeuralNet {
    return new NeuralNet(this.buffer);
  }

  /**
   * Produces a mutated offspring (mutates trainable weights while keeping obs norm intact).
   * Used by the browser's live "EVOLVE +1 GEN" tournament mode.
   */
  mutate(sigma: number, mutationRate: number, rng: () => number = Math.random): NeuralNet {
    const childBuf = new Float32Array(this.buffer);
    const scaledSigma = sigma * 0.35; // gentler sigma for 116K-param GRU
    for (let i = TRAINABLE_START_OFF; i < TOTAL_BUFFER_FLOATS; i++) {
      if (rng() < mutationRate) {
        childBuf[i] = clampWeight(childBuf[i] + gaussianRandom(rng) * scaledSigma);
      }
    }
    return new NeuralNet(childBuf);
  }

  /**
   * Combines two parent GRU policies via uniform/blend parameter crossover.
   */
  static crossover(a: NeuralNet, b: NeuralNet, rng: () => number = Math.random): NeuralNet {
    const pa = a.buffer;
    const pb = b.buffer;
    const childBuf = new Float32Array(pa);
    for (let i = TRAINABLE_START_OFF; i < TOTAL_BUFFER_FLOATS; i++) {
      const m = rng();
      if (m < 0.4) {
        childBuf[i] = pa[i];
      } else if (m < 0.8) {
        childBuf[i] = pb[i];
      } else {
        const alpha = rng();
        childBuf[i] = clampWeight(alpha * pa[i] + (1.0 - alpha) * pb[i]);
      }
    }
    return new NeuralNet(childBuf);
  }

  /**
   * Returns zero-copy Float32Array subarray views of the primary synaptic weight matrices
   * for real-time visualization in NeuralOverlay.ts.
   */
  getLayerWeights(): NeuralWeightViews {
    return {
      encW: this.encW,
      gruWih: this.gruWih,
      head1W: this.head1W,
      head2W: this.head2W,
    };
  }
}
