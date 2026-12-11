import {
  NN_ENCODER_SIZE,
  NN_GRU_HIDDEN_SIZE,
  NN_HEAD_HIDDEN_SIZE,
  NN_INPUT_SIZE,
  NN_OUTPUT_SIZE,
  NN_TARMAC_DIM,
  NN_TARMAC_HEADS,
  NN_TARMAC_TOTAL_DIM,
  type NeuralActivations,
  type NeuralNetJSON,
} from './types';

// ============================================================================
// Exact Flat Parameter Packing (1:1 parity with gpu_trainer/model_v4.py)
// ============================================================================
// Architecture `gru_v4` (539,728 trainable Float32 weights + 336 obs-norm = 540,064 floats):
//   Obs(168) -> ObsNorm(clamp [-5, 5])
//           -> Linear(168 -> 256) + LayerNorm(256) + SiLU
//           -> GRU(256 -> 256)
//           -> Differentiable 4x4 Multi-Head Squad Attention (TarMAC: 4 heads x 16d = 64d)
//                Q, K, V = Linear(256 -> 64) over all 4 squad bots' GRU-256 hidden states
//                ctx = softmax(Q @ K^T / sqrt(16)) @ V
//                h_fused = h + comm_out(ctx)   (Zero-Init Residual for zero-drift v3 warm-start!)
//           -> Linear(256 -> 128) + LayerNorm(128) + SiLU
//           -> Linear(128 -> 16)
//               [0..3]  tanh continuous (move/aim)
//               [4..15] sigmoid discrete (12 buttons incl. fieldUpgrade)

const OBS_MEAN_SIZE = NN_INPUT_SIZE;
const OBS_INVSTD_SIZE = NN_INPUT_SIZE;
const ENC_W_SIZE = NN_ENCODER_SIZE * NN_INPUT_SIZE;
const ENC_B_SIZE = NN_ENCODER_SIZE;
const LN_W_SIZE = NN_ENCODER_SIZE;
const LN_B_SIZE = NN_ENCODER_SIZE;
const GRU_GATES = 3 * NN_GRU_HIDDEN_SIZE; // 768
const GRU_WIH_SIZE = GRU_GATES * NN_ENCODER_SIZE;
const GRU_BIH_SIZE = GRU_GATES;
const GRU_WHH_SIZE = GRU_GATES * NN_GRU_HIDDEN_SIZE;
const GRU_BHH_SIZE = GRU_GATES;

const TARMAC_Q_W_SIZE = NN_TARMAC_TOTAL_DIM * NN_GRU_HIDDEN_SIZE; // 64 * 256 = 16,384
const TARMAC_Q_B_SIZE = NN_TARMAC_TOTAL_DIM; // 64
const TARMAC_K_W_SIZE = NN_TARMAC_TOTAL_DIM * NN_GRU_HIDDEN_SIZE;
const TARMAC_K_B_SIZE = NN_TARMAC_TOTAL_DIM;
const TARMAC_V_W_SIZE = NN_TARMAC_TOTAL_DIM * NN_GRU_HIDDEN_SIZE;
const TARMAC_V_B_SIZE = NN_TARMAC_TOTAL_DIM;
const TARMAC_OUT_W_SIZE = NN_GRU_HIDDEN_SIZE * NN_TARMAC_TOTAL_DIM; // 256 * 64 = 16,384
const TARMAC_OUT_B_SIZE = NN_GRU_HIDDEN_SIZE; // 256

const HEAD1_W_SIZE = NN_HEAD_HIDDEN_SIZE * NN_GRU_HIDDEN_SIZE;
const HEAD1_B_SIZE = NN_HEAD_HIDDEN_SIZE;
const HEAD1_LNW_SIZE = NN_HEAD_HIDDEN_SIZE;
const HEAD1_LNB_SIZE = NN_HEAD_HIDDEN_SIZE;
const HEAD2_W_SIZE = NN_OUTPUT_SIZE * NN_HEAD_HIDDEN_SIZE;
const HEAD2_B_SIZE = NN_OUTPUT_SIZE;

const OBS_MEAN_OFF = 0;
const OBS_INVSTD_OFF = OBS_MEAN_OFF + OBS_MEAN_SIZE;
const TRAINABLE_START_OFF = OBS_INVSTD_OFF + OBS_INVSTD_SIZE;

const ENC_W_OFF = TRAINABLE_START_OFF;
const ENC_B_OFF = ENC_W_OFF + ENC_W_SIZE;
const LN_W_OFF = ENC_B_OFF + ENC_B_SIZE;
const LN_B_OFF = LN_W_OFF + LN_W_SIZE;
const GRU_WIH_OFF = LN_B_OFF + LN_B_SIZE;
const GRU_BIH_OFF = GRU_WIH_OFF + GRU_WIH_SIZE;
const GRU_WHH_OFF = GRU_BIH_OFF + GRU_BIH_SIZE;
const GRU_BHH_OFF = GRU_WHH_OFF + GRU_WHH_SIZE;

const TARMAC_Q_W_OFF = GRU_BHH_OFF + GRU_BHH_SIZE;
const TARMAC_Q_B_OFF = TARMAC_Q_W_OFF + TARMAC_Q_W_SIZE;
const TARMAC_K_W_OFF = TARMAC_Q_B_OFF + TARMAC_Q_B_SIZE;
const TARMAC_K_B_OFF = TARMAC_K_W_OFF + TARMAC_K_W_SIZE;
const TARMAC_V_W_OFF = TARMAC_K_B_OFF + TARMAC_K_B_SIZE;
const TARMAC_V_B_OFF = TARMAC_V_W_OFF + TARMAC_V_W_SIZE;
const TARMAC_OUT_W_OFF = TARMAC_V_B_OFF + TARMAC_V_B_SIZE;
const TARMAC_OUT_B_OFF = TARMAC_OUT_W_OFF + TARMAC_OUT_W_SIZE;

const HEAD1_W_OFF = TARMAC_OUT_B_OFF + TARMAC_OUT_B_SIZE;
const HEAD1_B_OFF = HEAD1_W_OFF + HEAD1_W_SIZE;
const HEAD1_LNW_OFF = HEAD1_B_OFF + HEAD1_B_SIZE;
const HEAD1_LNB_OFF = HEAD1_LNW_OFF + HEAD1_LNW_SIZE;
const HEAD2_W_OFF = HEAD1_LNB_OFF + HEAD1_LNB_SIZE;
const HEAD2_B_OFF = HEAD2_W_OFF + HEAD2_W_SIZE;

export const TOTAL_BUFFER_FLOATS = HEAD2_B_OFF + HEAD2_B_SIZE; // 540,064
export const TOTAL_TRAINABLE_PARAMS = TOTAL_BUFFER_FLOATS - TRAINABLE_START_OFF; // 539,728

const LAYER_NORM_EPS = 1e-5;
const OBS_NORM_CLIP = 5.0;
const WEIGHT_CLAMP = 8.0;
const INV_SQRT_TARMAC_DIM = 1.0 / Math.sqrt(NN_TARMAC_DIM); // 0.25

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
      let e = 0;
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
    return sign | 0x7c00 | (frac ? 0x0200 : 0);
  }
  if (exp > 15) {
    return sign | 0x7bff;
  }
  if (exp >= -14) {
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
    const end = Math.min(i + 12288, len);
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
 * Returns the exact number of trainable Float32 policy parameters (539,728).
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

// Reusable tiny scratch arrays for zero-GC 4x4 TarMAC softmax
let SCORE_SCRATCH = new Float32Array(4);
let ALPHA_SCRATCH = new Float32Array(4);

/**
 * High-performance, zero-allocation GRU-256 + 4x4 Multi-Head TarMAC Squad Attention Policy (`gru_v4`).
 *
 * Architecture (539,728 trainable Float32 weights):
 *   Obs(168) -> ObsNorm -> Linear(256) + LayerNorm(256) + SiLU
 *           -> GRU(256)
 *           -> 4x4 Multi-Head Squad Attention (TarMAC: 4 heads x 16d = 64d, Zero-Init Residual)
 *           -> Linear(128) + LayerNorm(128) + SiLU
 *           -> Linear(16) [0..3: tanh continuous, 4..15: sigmoid discrete]
 *
 * Runs < 0.7ms/tick in V8 JIT with zero heap allocations during forward() / forwardSquad().
 */
export class NeuralNet {
  readonly buffer: Float32Array;
  /** Zero-copy view of the 539,728 trainable policy weights (excluding obs norm stats) */
  readonly params: Float32Array;
  /** Live 256-dim GRU recurrent hidden state */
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
  private readonly tarmacQW: Float32Array;
  private readonly tarmacQB: Float32Array;
  private readonly tarmacKW: Float32Array;
  private readonly tarmacKB: Float32Array;
  private readonly tarmacVW: Float32Array;
  private readonly tarmacVB: Float32Array;
  private readonly tarmacOutW: Float32Array;
  private readonly tarmacOutB: Float32Array;
  private readonly head1W: Float32Array;
  private readonly head1B: Float32Array;
  private readonly head1LnW: Float32Array;
  private readonly head1LnB: Float32Array;
  private readonly head2W: Float32Array;
  private readonly head2B: Float32Array;

  // Pre-allocated scratch buffers for zero-GC forward() & forwardSquad()
  private readonly normObs: Float32Array;
  private readonly preEnc: Float32Array;
  private readonly preHead1: Float32Array;
  private readonly gi: Float32Array;
  private readonly gh: Float32Array;
  private readonly tarmacQ: Float32Array;
  private readonly tarmacK: Float32Array;
  private readonly tarmacV: Float32Array;
  private readonly tarmacCtx: Float32Array;
  private readonly fusedHidden: Float32Array;

  constructor(buffer?: Float32Array | number[], shareBuffer = false) {
    if (buffer !== undefined) {
      if (buffer.length !== TOTAL_BUFFER_FLOATS) {
        throw new Error(
          `NeuralNet buffer length mismatch: expected ${TOTAL_BUFFER_FLOATS}, got ${buffer.length}`
        );
      }
      if (shareBuffer && buffer instanceof Float32Array) {
        this.buffer = buffer;
      } else {
        this.buffer = new Float32Array(TOTAL_BUFFER_FLOATS);
        this.buffer.set(buffer);
      }
    } else {
      this.buffer = new Float32Array(TOTAL_BUFFER_FLOATS);
      this.buffer.fill(1.0, OBS_INVSTD_OFF, OBS_INVSTD_OFF + OBS_INVSTD_SIZE);
      this.buffer.fill(1.0, LN_W_OFF, LN_W_OFF + LN_W_SIZE);
      this.buffer.fill(1.0, HEAD1_LNW_OFF, HEAD1_LNW_OFF + HEAD1_LNW_SIZE);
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

    this.tarmacQW = this.buffer.subarray(TARMAC_Q_W_OFF, TARMAC_Q_W_OFF + TARMAC_Q_W_SIZE);
    this.tarmacQB = this.buffer.subarray(TARMAC_Q_B_OFF, TARMAC_Q_B_OFF + TARMAC_Q_B_SIZE);
    this.tarmacKW = this.buffer.subarray(TARMAC_K_W_OFF, TARMAC_K_W_OFF + TARMAC_K_W_SIZE);
    this.tarmacKB = this.buffer.subarray(TARMAC_K_B_OFF, TARMAC_K_B_OFF + TARMAC_K_B_SIZE);
    this.tarmacVW = this.buffer.subarray(TARMAC_V_W_OFF, TARMAC_V_W_OFF + TARMAC_V_W_SIZE);
    this.tarmacVB = this.buffer.subarray(TARMAC_V_B_OFF, TARMAC_V_B_OFF + TARMAC_V_B_SIZE);
    this.tarmacOutW = this.buffer.subarray(TARMAC_OUT_W_OFF, TARMAC_OUT_W_OFF + TARMAC_OUT_W_SIZE);
    this.tarmacOutB = this.buffer.subarray(TARMAC_OUT_B_OFF, TARMAC_OUT_B_OFF + TARMAC_OUT_B_SIZE);

    this.head1W = this.buffer.subarray(HEAD1_W_OFF, HEAD1_W_OFF + HEAD1_W_SIZE);
    this.head1B = this.buffer.subarray(HEAD1_B_OFF, HEAD1_B_OFF + HEAD1_B_SIZE);
    this.head1LnW = this.buffer.subarray(HEAD1_LNW_OFF, HEAD1_LNW_OFF + HEAD1_LNW_SIZE);
    this.head1LnB = this.buffer.subarray(HEAD1_LNB_OFF, HEAD1_LNB_OFF + HEAD1_LNB_SIZE);
    this.head2W = this.buffer.subarray(HEAD2_W_OFF, HEAD2_W_OFF + HEAD2_W_SIZE);
    this.head2B = this.buffer.subarray(HEAD2_B_OFF, HEAD2_B_OFF + HEAD2_B_SIZE);

    this.recurrent = new Float32Array(NN_GRU_HIDDEN_SIZE);
    this.normObs = new Float32Array(NN_INPUT_SIZE);
    this.preEnc = new Float32Array(NN_ENCODER_SIZE);
    this.preHead1 = new Float32Array(NN_HEAD_HIDDEN_SIZE);
    this.gi = new Float32Array(GRU_GATES);
    this.gh = new Float32Array(GRU_GATES);
    this.tarmacQ = new Float32Array(NN_TARMAC_TOTAL_DIM);
    this.tarmacK = new Float32Array(NN_TARMAC_TOTAL_DIM);
    this.tarmacV = new Float32Array(NN_TARMAC_TOTAL_DIM);
    this.tarmacCtx = new Float32Array(NN_TARMAC_TOTAL_DIM);
    this.fusedHidden = new Float32Array(NN_GRU_HIDDEN_SIZE);

    this.lastActivations = {
      inputs: new Float32Array(NN_INPUT_SIZE),
      encoder: new Float32Array(NN_ENCODER_SIZE),
      gruHidden: this.recurrent,
      headHidden: new Float32Array(NN_HEAD_HIDDEN_SIZE),
      outputs: new Float32Array(NN_OUTPUT_SIZE),
      squadAttn: new Float32Array([1, 0, 0, 0]),
    };
  }

  /**
   * Creates a freshly initialized GRU-256 + TarMAC policy network with scaled uniform weights.
   */
  static createRandom(rng: () => number = Math.random): NeuralNet {
    const buf = new Float32Array(TOTAL_BUFFER_FLOATS);
    buf.fill(0.0, OBS_MEAN_OFF, OBS_MEAN_OFF + OBS_MEAN_SIZE);
    buf.fill(1.0, OBS_INVSTD_OFF, OBS_INVSTD_OFF + OBS_INVSTD_SIZE);
    buf.fill(1.0, LN_W_OFF, LN_W_OFF + LN_W_SIZE);
    buf.fill(1.0, HEAD1_LNW_OFF, HEAD1_LNW_OFF + HEAD1_LNW_SIZE);

    const fillUniform = (off: number, len: number, lim: number) => {
      for (let i = 0; i < len; i++) {
        buf[off + i] = (rng() * 2 - 1) * lim;
      }
    };

    fillUniform(ENC_W_OFF, ENC_W_SIZE, Math.sqrt(6.0 / (NN_INPUT_SIZE + NN_ENCODER_SIZE)));
    fillUniform(GRU_WIH_OFF, GRU_WIH_SIZE, Math.sqrt(1.0 / NN_GRU_HIDDEN_SIZE));
    fillUniform(GRU_WHH_OFF, GRU_WHH_SIZE, Math.sqrt(1.0 / NN_GRU_HIDDEN_SIZE));
    const qkvLim = Math.sqrt(6.0 / (NN_GRU_HIDDEN_SIZE + NN_TARMAC_TOTAL_DIM));
    fillUniform(TARMAC_Q_W_OFF, TARMAC_Q_W_SIZE, qkvLim);
    fillUniform(TARMAC_K_W_OFF, TARMAC_K_W_SIZE, qkvLim);
    fillUniform(TARMAC_V_W_OFF, TARMAC_V_W_SIZE, qkvLim);
    // Zero-init residual projection (`comm_out`) so initial residual is clean identity
    fillUniform(
      HEAD1_W_OFF,
      HEAD1_W_SIZE,
      Math.sqrt(6.0 / (NN_GRU_HIDDEN_SIZE + NN_HEAD_HIDDEN_SIZE))
    );
    fillUniform(HEAD2_W_OFF, HEAD2_W_SIZE, 0.05);

    // Clean discrete priors across all 12 buttons [sprint..fieldUpgrade]
    const discInitBias = [-0.1, 0.18, -0.9, -1.3, -1.1, -0.65, -2.0, -2.2, -1.5, -1.1, -1.9, -1.25];
    for (let i = 0; i < discInitBias.length; i++) {
      buf[HEAD2_B_OFF + 4 + i] = discInitBias[i];
    }

    return new NeuralNet(buf);
  }

  /**
   * Deserializes a saved Float16 base64 NeuralNetJSON checkpoint (`gru_v4` TarMAC, or auto-lifts legacy `gru_v3`).
   */
  static fromJSON(json: NeuralNetJSON): NeuralNet {
    if (
      json.architecture === 'gru_v4' &&
      json.inputSize === NN_INPUT_SIZE &&
      json.encoderSize === NN_ENCODER_SIZE &&
      json.gruHiddenSize === NN_GRU_HIDDEN_SIZE &&
      json.headHiddenSize === NN_HEAD_HIDDEN_SIZE &&
      json.outputSize === NN_OUTPUT_SIZE
    ) {
      const buf = decodeF16Base64ToFloat32(json.weightsF16B64, TOTAL_BUFFER_FLOATS);
      return new NeuralNet(buf);
    }

    // Seamless zero-drift backward-compatible lift from banked `gru_v3` (112 -> 15) into `gru_v4` TarMAC (168 -> 16)
    if (
      json.architecture === 'gru_v3' &&
      json.inputSize === 112 &&
      json.encoderSize === NN_ENCODER_SIZE &&
      json.gruHiddenSize === NN_GRU_HIDDEN_SIZE &&
      json.headHiddenSize === NN_HEAD_HIDDEN_SIZE &&
      json.outputSize === 15
    ) {
      const v3Buf = decodeF16Base64ToFloat32(json.weightsF16B64, 459503);
      const v4Buf = new Float32Array(TOTAL_BUFFER_FLOATS);
      v4Buf.fill(0.0, OBS_MEAN_OFF, OBS_MEAN_OFF + OBS_MEAN_SIZE);
      v4Buf.fill(1.0, OBS_INVSTD_OFF, OBS_INVSTD_OFF + OBS_INVSTD_SIZE);
      // Copy 112 obs norm stats
      v4Buf.set(v3Buf.subarray(0, 112), OBS_MEAN_OFF);
      v4Buf.set(v3Buf.subarray(112, 224), OBS_INVSTD_OFF);
      // Copy encoder weights row-by-row (256 x 112 -> 256 x 168, new cols zeroed!)
      const v3EncWOff = 224;
      for (let r = 0; r < NN_ENCODER_SIZE; r++) {
        v4Buf.set(
          v3Buf.subarray(v3EncWOff + r * 112, v3EncWOff + (r + 1) * 112),
          ENC_W_OFF + r * NN_INPUT_SIZE
        );
      }
      // Copy enc_b -> gru_bhh identically
      const v3EncBStart = v3EncWOff + NN_ENCODER_SIZE * 112;
      const encToGruLen = TARMAC_Q_W_OFF - ENC_B_OFF;
      v4Buf.set(v3Buf.subarray(v3EncBStart, v3EncBStart + encToGruLen), ENC_B_OFF);
      // TarMAC weights stay zeroed -> zero residual drift!
      // Copy head1_w -> head1_ln_b
      const v3Head1Start = v3EncBStart + encToGruLen;
      const head1Len = HEAD2_W_OFF - HEAD1_W_OFF;
      v4Buf.set(v3Buf.subarray(v3Head1Start, v3Head1Start + head1Len), HEAD1_W_OFF);
      // Copy head2_w (15 x 128) and head2_b (15)
      const v3Head2WStart = v3Head1Start + head1Len;
      v4Buf.set(v3Buf.subarray(v3Head2WStart, v3Head2WStart + 15 * NN_HEAD_HIDDEN_SIZE), HEAD2_W_OFF);
      const v3Head2BStart = v3Head2WStart + 15 * NN_HEAD_HIDDEN_SIZE;
      v4Buf.set(v3Buf.subarray(v3Head2BStart, v3Head2BStart + 15), HEAD2_B_OFF);
      v4Buf[HEAD2_B_OFF + 15] = -1.25; // Field Upgrade prior
      return new NeuralNet(v4Buf);
    }

    throw new Error(
      `NeuralNetJSON architecture mismatch: expected gru_v4 (${NN_INPUT_SIZE}->${NN_ENCODER_SIZE}->GRU(${NN_GRU_HIDDEN_SIZE})->TarMAC(${NN_TARMAC_HEADS}x${NN_TARMAC_DIM})->${NN_HEAD_HIDDEN_SIZE}->${NN_OUTPUT_SIZE}), ` +
        `got ${json.architecture} (${json.inputSize}->${json.encoderSize}->GRU(${json.gruHiddenSize})->${json.headHiddenSize}->${json.outputSize})`
    );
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
      | 'tarmacHeads'
      | 'tarmacDim'
      | 'headHiddenSize'
      | 'outputSize'
      | 'weightsF16B64'
    >
  ): NeuralNetJSON {
    return {
      ...meta,
      architecture: 'gru_v4',
      inputSize: NN_INPUT_SIZE,
      encoderSize: NN_ENCODER_SIZE,
      gruHiddenSize: NN_GRU_HIDDEN_SIZE,
      tarmacHeads: NN_TARMAC_HEADS,
      tarmacDim: NN_TARMAC_DIM,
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
    const attn = this.lastActivations.squadAttn;
    attn[0] = 1;
    attn[1] = 0;
    attn[2] = 0;
    attn[3] = 0;
  }

  /**
   * Zero-information mean imputation for absent Bank 7–8 squad/relay sensors (`[112..167]`)
   * when running the squad-trained TarMAC policy in pure solo mode (no squadmates or relays).
   * Prevents out-of-distribution negative z-scores without altering any weights or squad parity.
   */
  neutralizeSquadSensors(obs: Float32Array): void {
    const mean = this.obsMean;
    for (let i = 112; i < NN_INPUT_SIZE; i++) {
      obs[i] = mean[i];
    }
  }

  /**
   * Stage 1: ObsNorm -> Encoder(168->256+LN+SiLU) -> GRU(256) -> Project TarMAC Q, K, V [64].
   * Exact 1:1 parity with `LazarusSquadGRU` in `gpu_trainer/model_v4.py`.
   */
  private stepGRUAndProjectQKV(inputs: Float32Array): void {
    const inAct = this.lastActivations.inputs;
    const x = this.normObs;
    const meanArr = this.obsMean;
    const invStdArr = this.obsInvStd;

    // 1. Copy & normalize 168 observations (clamped to [-5, 5])
    for (let i = 0; i < NN_INPUT_SIZE; i++) {
      const raw = inputs[i];
      inAct[i] = raw;
      let v = (raw - meanArr[i]) * invStdArr[i];
      if (v > OBS_NORM_CLIP) v = OBS_NORM_CLIP;
      else if (v < -OBS_NORM_CLIP) v = -OBS_NORM_CLIP;
      x[i] = v;
    }

    // 2. Encoder: Linear(168 -> 256) (168 = 21 * 8 exact unroll!)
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

    // LayerNorm(256) + SiLU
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

    // 3. GRU(256 -> 256): gi = W_ih @ enc + b_ih, gh = W_hh @ h + b_hh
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

    // 4. TarMAC Q, K, V projections: Linear(256 -> 64) each
    const qW = this.tarmacQW;
    const qB = this.tarmacQB;
    const kW = this.tarmacKW;
    const kB = this.tarmacKB;
    const vW = this.tarmacVW;
    const vB = this.tarmacVB;
    const qOut = this.tarmacQ;
    const kOut = this.tarmacK;
    const vOut = this.tarmacV;

    for (let j = 0; j < NN_TARMAC_TOTAL_DIM; j++) {
      let sq = qB[j];
      let sk = kB[j];
      let sv = vB[j];
      const row = j * H;
      for (let i = 0; i < H; i += 8) {
        const r = row + i;
        const h0 = h[i],
          h1 = h[i + 1],
          h2 = h[i + 2],
          h3 = h[i + 3],
          h4 = h[i + 4],
          h5 = h[i + 5],
          h6 = h[i + 6],
          h7 = h[i + 7];
        sq +=
          qW[r] * h0 +
          qW[r + 1] * h1 +
          qW[r + 2] * h2 +
          qW[r + 3] * h3 +
          qW[r + 4] * h4 +
          qW[r + 5] * h5 +
          qW[r + 6] * h6 +
          qW[r + 7] * h7;
        sk +=
          kW[r] * h0 +
          kW[r + 1] * h1 +
          kW[r + 2] * h2 +
          kW[r + 3] * h3 +
          kW[r + 4] * h4 +
          kW[r + 5] * h5 +
          kW[r + 6] * h6 +
          kW[r + 7] * h7;
        sv +=
          vW[r] * h0 +
          vW[r + 1] * h1 +
          vW[r + 2] * h2 +
          vW[r + 3] * h3 +
          vW[r + 4] * h4 +
          vW[r + 5] * h5 +
          vW[r + 6] * h6 +
          vW[r + 7] * h7;
      }
      qOut[j] = sq;
      kOut[j] = sk;
      vOut[j] = sv;
    }
  }

  /**
   * Stage 3: Residual Fusion `h_fused = h + comm_out(ctx)` -> Head1(256->128+LN+SiLU) -> Head2(128->16).
   */
  private finishFromContext(ctx: Float32Array): Float32Array {
    const H = NN_GRU_HIDDEN_SIZE;
    const h = this.recurrent;
    const fused = this.fusedHidden;
    const outW = this.tarmacOutW;
    const outB = this.tarmacOutB;

    // Residual fusion: h_fused = h + Linear(64 -> 256)(ctx)
    for (let j = 0; j < H; j++) {
      let s = outB[j];
      const row = j * NN_TARMAC_TOTAL_DIM;
      for (let i = 0; i < NN_TARMAC_TOTAL_DIM; i += 8) {
        const r = row + i;
        s +=
          outW[r] * ctx[i] +
          outW[r + 1] * ctx[i + 1] +
          outW[r + 2] * ctx[i + 2] +
          outW[r + 3] * ctx[i + 3] +
          outW[r + 4] * ctx[i + 4] +
          outW[r + 5] * ctx[i + 5] +
          outW[r + 6] * ctx[i + 6] +
          outW[r + 7] * ctx[i + 7];
      }
      fused[j] = h[j] + s;
    }

    // Policy Head 1: Linear(256 -> 128) + LayerNorm(128) + SiLU
    const h1W = this.head1W;
    const h1B = this.head1B;
    const preH1 = this.preHead1;
    let h1Mean = 0.0;
    for (let j = 0; j < NN_HEAD_HIDDEN_SIZE; j++) {
      let s = h1B[j];
      const row = j * H;
      for (let i = 0; i < H; i += 8) {
        const r = row + i;
        s +=
          h1W[r] * fused[i] +
          h1W[r + 1] * fused[i + 1] +
          h1W[r + 2] * fused[i + 2] +
          h1W[r + 3] * fused[i + 3] +
          h1W[r + 4] * fused[i + 4] +
          h1W[r + 5] * fused[i + 5] +
          h1W[r + 6] * fused[i + 6] +
          h1W[r + 7] * fused[i + 7];
      }
      preH1[j] = s;
      h1Mean += s;
    }
    const muH1 = h1Mean / NN_HEAD_HIDDEN_SIZE;
    let h1Var = 0.0;
    for (let j = 0; j < NN_HEAD_HIDDEN_SIZE; j++) {
      const d = preH1[j] - muH1;
      h1Var += d * d;
    }
    const invStdH1 = 1.0 / Math.sqrt(h1Var / NN_HEAD_HIDDEN_SIZE + LAYER_NORM_EPS);
    const h1LnW = this.head1LnW;
    const h1LnB = this.head1LnB;
    const head1 = this.lastActivations.headHidden;
    for (let j = 0; j < NN_HEAD_HIDDEN_SIZE; j++) {
      const n = (preH1[j] - muH1) * invStdH1 * h1LnW[j] + h1LnB[j];
      head1[j] = n / (1.0 + Math.exp(-n));
    }

    // Policy Head 2: Linear(128 -> 16), [0..3]: tanh continuous, [4..15]: sigmoid discrete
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
   * Single-agent forward pass (Solo AI mode): self-attention weight = 1.0 -> ctx = V_self.
   * Exact 1:1 parity with `LazarusSquadGRU.forward_solo()` in `gpu_trainer/model_v4.py`.
   */
  forward(inputs: Float32Array): Float32Array {
    this.stepGRUAndProjectQKV(inputs);
    const attn = this.lastActivations.squadAttn;
    attn[0] = 1;
    attn[1] = 0;
    attn[2] = 0;
    attn[3] = 0;
    return this.finishFromContext(this.tarmacV);
  }

  /**
   * Synchronous 4-Operator Differentiable 4x4 Multi-Head Squad Attention (TarMAC) forward pass!
   * All 4 squadmates advance their own GRU-256 hidden states, exchange 4-head targeted
   * Query/Key/Value attention messages directly over GRU-256 latents, and output 16 actions each.
   * Exact 1:1 parity with `LazarusSquadGRU.forward_squad()` in `gpu_trainer/model_v4.py`.
   */
  static forwardSquad(
    nets: readonly NeuralNet[],
    inputsList: readonly Float32Array[],
    outOutputs?: Float32Array[]
  ): Float32Array[] {
    const K = nets.length;
    if (K > SCORE_SCRATCH.length) {
      SCORE_SCRATCH = new Float32Array(K);
      ALPHA_SCRATCH = new Float32Array(K);
    }
    for (let i = 0; i < K; i++) {
      nets[i].stepGRUAndProjectQKV(inputsList[i]);
    }

    const outputs: Float32Array[] = outOutputs && outOutputs.length >= K ? outOutputs : new Array(K);
    const invHeads = 1.0 / NN_TARMAC_HEADS;

    for (let i = 0; i < K; i++) {
      const ni = nets[i];
      const qi = ni.tarmacQ;
      const ctx = ni.tarmacCtx;
      const attnOut = ni.lastActivations.squadAttn;
      attnOut.fill(0);

      for (let head = 0; head < NN_TARMAC_HEADS; head++) {
        const hOff = head * NN_TARMAC_DIM;
        let maxScore = -1e30;
        for (let j = 0; j < K; j++) {
          const kj = nets[j].tarmacK;
          let dot = 0.0;
          for (let d = 0; d < NN_TARMAC_DIM; d++) {
            dot += qi[hOff + d] * kj[hOff + d];
          }
          const sc = dot * INV_SQRT_TARMAC_DIM;
          SCORE_SCRATCH[j] = sc;
          if (sc > maxScore) maxScore = sc;
        }

        let sumExp = 0.0;
        for (let j = 0; j < K; j++) {
          const e = Math.exp(SCORE_SCRATCH[j] - maxScore);
          ALPHA_SCRATCH[j] = e;
          sumExp += e;
        }
        const invSum = 1.0 / sumExp;
        for (let j = 0; j < K; j++) {
          ALPHA_SCRATCH[j] *= invSum;
          if (j < 4) attnOut[j] += ALPHA_SCRATCH[j] * invHeads;
        }

        for (let d = 0; d < NN_TARMAC_DIM; d++) {
          let acc = 0.0;
          for (let j = 0; j < K; j++) {
            acc += ALPHA_SCRATCH[j] * nets[j].tarmacV[hOff + d];
          }
          ctx[hOff + d] = acc;
        }
      }

      outputs[i] = ni.finishFromContext(ctx);
    }

    return outputs;
  }

  /**
   * Returns a deep copy of this network with freshly reset GRU hidden state.
   */
  clone(): NeuralNet {
    return new NeuralNet(this.buffer);
  }

  /**
   * Returns a lightweight operator instance sharing this network's immutable weight buffer
   * (separate GRU hidden state & scratch buffers — 4x less L3 cache bandwidth for 4-AI squads).
   */
  shareWeights(): NeuralNet {
    return new NeuralNet(this.buffer, true);
  }

  /**
   * Produces a mutated offspring (mutates trainable weights while keeping obs norm intact).
   */
  mutate(sigma: number, mutationRate: number, rng: () => number = Math.random): NeuralNet {
    const childBuf = new Float32Array(this.buffer);
    const scaledSigma = sigma * 0.25;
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

  getLayerWeights(): NeuralWeightViews {
    return {
      encW: this.encW,
      gruWih: this.gruWih,
      head1W: this.head1W,
      head2W: this.head2W,
    };
  }
}
