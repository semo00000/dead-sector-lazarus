import {
  NN_HIDDEN1_SIZE,
  NN_HIDDEN2_SIZE,
  NN_INPUT_SIZE,
  NN_OUTPUT_SIZE,
  NN_RECURRENT_SIZE,
  type NeuralActivations,
  type NeuralNetJSON,
} from './types';

// Layer dimensions & sequential parameter packing: W1, b1, W2, b2, W3, b3
const L1_IN_SIZE = NN_INPUT_SIZE + NN_RECURRENT_SIZE; // 40
const W1_SIZE = L1_IN_SIZE * NN_HIDDEN1_SIZE; // 1280
const B1_SIZE = NN_HIDDEN1_SIZE; // 32
const W2_SIZE = NN_HIDDEN1_SIZE * NN_HIDDEN2_SIZE; // 768
const B2_SIZE = NN_HIDDEN2_SIZE; // 24
const W3_SIZE = NN_HIDDEN2_SIZE * NN_OUTPUT_SIZE; // 288
const B3_SIZE = NN_OUTPUT_SIZE; // 12

const W1_OFFSET = 0;
const B1_OFFSET = W1_OFFSET + W1_SIZE; // 1280
const W2_OFFSET = B1_OFFSET + B1_SIZE; // 1312
const B2_OFFSET = W2_OFFSET + W2_SIZE; // 2080
const W3_OFFSET = B2_OFFSET + B2_SIZE; // 2104
const B3_OFFSET = W3_OFFSET + W3_SIZE; // 2392
const TOTAL_PARAMS = B3_OFFSET + B3_SIZE; // 2404

const WEIGHT_CLAMP = 6.0;
const RECURRENT_NEW_WEIGHT = 0.85;
const RECURRENT_DECAY_WEIGHT = 0.15;

function clampWeight(v: number): number {
  return v < -WEIGHT_CLAMP ? -WEIGHT_CLAMP : v > WEIGHT_CLAMP ? WEIGHT_CLAMP : v;
}

function gaussianRandom(rng: () => number): number {
  let u1 = rng();
  while (u1 <= 1e-12) {
    u1 = rng();
  }
  const u2 = rng();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

/**
 * Returns the exact number of Float32 parameters in the DEAD SECTOR recurrent neural network
 * (W1: 40x32 + b1: 32 + W2: 32x24 + b2: 24 + W3: 24x12 + b3: 12 = 2404).
 */
export function getTotalParamCount(): number {
  return TOTAL_PARAMS;
}

/**
 * Elman-style Recurrent Feedforward Neural Network for DEAD SECTOR's autonomous AI survivor.
 *
 * Architecture:
 * - Input (32) + Recurrent Memory (8) = 40 -> Hidden1 (32, tanh) -> Hidden2 (24, tanh) -> Output (12)
 * - First 8 activations of Hidden2 update the leaky recurrent state:
 *     recurrent[i] = 0.85 * h2[i] + 0.15 * prevRecurrent[i]
 * - Output activations:
 *     [0..3] (moveForward, moveStrafe, turnYaw, aimPitch): tanh in [-1, 1]
 *     [4..11] (sprint, fire, ads, reload, knife, interact, grenade, switchWeapon): sigmoid in (0, 1)
 *
 * Weight matrix layout in `params` is row-major by output neuron:
 * - w1[outIdx * 40 + inIdx]
 * - w2[outIdx * 32 + inIdx]
 * - w3[outIdx * 24 + inIdx]
 */
export class NeuralNet {
  readonly params: Float32Array;
  readonly recurrent: Float32Array;
  readonly lastActivations: NeuralActivations;

  // Zero-copy views into `params`
  private readonly w1: Float32Array;
  private readonly b1: Float32Array;
  private readonly w2: Float32Array;
  private readonly b2: Float32Array;
  private readonly w3: Float32Array;
  private readonly b3: Float32Array;

  // Pre-allocated scratch input buffer [inputs(32) | prevRecurrent(8)] for zero-allocation forward()
  private readonly l1Input: Float32Array;

  constructor(params?: Float32Array | number[]) {
    this.params = new Float32Array(TOTAL_PARAMS);
    if (params !== undefined) {
      if (params.length !== TOTAL_PARAMS) {
        throw new Error(
          `NeuralNet parameter length mismatch: expected ${TOTAL_PARAMS}, got ${params.length}`
        );
      }
      this.params.set(params);
    }

    this.w1 = this.params.subarray(W1_OFFSET, W1_OFFSET + W1_SIZE);
    this.b1 = this.params.subarray(B1_OFFSET, B1_OFFSET + B1_SIZE);
    this.w2 = this.params.subarray(W2_OFFSET, W2_OFFSET + W2_SIZE);
    this.b2 = this.params.subarray(B2_OFFSET, B2_OFFSET + B2_SIZE);
    this.w3 = this.params.subarray(W3_OFFSET, W3_OFFSET + W3_SIZE);
    this.b3 = this.params.subarray(B3_OFFSET, B3_OFFSET + B3_SIZE);

    this.recurrent = new Float32Array(NN_RECURRENT_SIZE);
    this.l1Input = new Float32Array(L1_IN_SIZE);

    this.lastActivations = {
      inputs: new Float32Array(NN_INPUT_SIZE),
      recurrent: this.recurrent,
      hidden1: new Float32Array(NN_HIDDEN1_SIZE),
      hidden2: new Float32Array(NN_HIDDEN2_SIZE),
      outputs: new Float32Array(NN_OUTPUT_SIZE),
    };
  }

  /**
   * Creates a freshly initialized neural network using Xavier/Glorot uniform initialization
   * so hidden neurons start in their active, non-saturated regime.
   */
  static createRandom(rng: () => number = Math.random): NeuralNet {
    const params = new Float32Array(TOTAL_PARAMS);

    // Layer 1 weights: Xavier/Glorot uniform [-limit, +limit]
    const limit1 = Math.sqrt(6.0 / (L1_IN_SIZE + NN_HIDDEN1_SIZE));
    for (let i = 0; i < W1_SIZE; i++) {
      params[W1_OFFSET + i] = (rng() * 2 - 1) * limit1;
    }
    for (let i = 0; i < B1_SIZE; i++) {
      params[B1_OFFSET + i] = (rng() * 2 - 1) * 0.08;
    }

    // Layer 2 weights: Xavier/Glorot uniform
    const limit2 = Math.sqrt(6.0 / (NN_HIDDEN1_SIZE + NN_HIDDEN2_SIZE));
    for (let i = 0; i < W2_SIZE; i++) {
      params[W2_OFFSET + i] = (rng() * 2 - 1) * limit2;
    }
    for (let i = 0; i < B2_SIZE; i++) {
      params[B2_OFFSET + i] = (rng() * 2 - 1) * 0.08;
    }

    // Layer 3 weights: Xavier/Glorot uniform
    const limit3 = Math.sqrt(6.0 / (NN_HIDDEN2_SIZE + NN_OUTPUT_SIZE));
    for (let i = 0; i < W3_SIZE; i++) {
      params[W3_OFFSET + i] = (rng() * 2 - 1) * limit3;
    }
    for (let i = 0; i < B3_SIZE; i++) {
      params[B3_OFFSET + i] = (rng() * 2 - 1) * 0.1;
    }

    return new NeuralNet(params);
  }

  /**
   * Deserializes a saved NeuralNetJSON checkpoint and validates architecture dimensions.
   */
  static fromJSON(json: NeuralNetJSON): NeuralNet {
    if (
      json.inputSize !== NN_INPUT_SIZE ||
      json.recurrentSize !== NN_RECURRENT_SIZE ||
      json.hidden1Size !== NN_HIDDEN1_SIZE ||
      json.hidden2Size !== NN_HIDDEN2_SIZE ||
      json.outputSize !== NN_OUTPUT_SIZE
    ) {
      throw new Error(
        `NeuralNetJSON architecture mismatch: expected (${NN_INPUT_SIZE}+${NN_RECURRENT_SIZE})->${NN_HIDDEN1_SIZE}->${NN_HIDDEN2_SIZE}->${NN_OUTPUT_SIZE}, ` +
          `got (${json.inputSize}+${json.recurrentSize})->${json.hidden1Size}->${json.hidden2Size}->${json.outputSize}`
      );
    }
    return new NeuralNet(json.params);
  }

  /**
   * Serializes the network into a compact JSON checkpoint with weights rounded to 4 decimal places.
   */
  toJSON(
    meta: Omit<
      NeuralNetJSON,
      'inputSize' | 'recurrentSize' | 'hidden1Size' | 'hidden2Size' | 'outputSize' | 'params'
    >
  ): NeuralNetJSON {
    const roundedParams = new Array<number>(TOTAL_PARAMS);
    for (let i = 0; i < TOTAL_PARAMS; i++) {
      roundedParams[i] = Math.round(this.params[i] * 10000) / 10000;
    }

    return {
      ...meta,
      inputSize: NN_INPUT_SIZE,
      recurrentSize: NN_RECURRENT_SIZE,
      hidden1Size: NN_HIDDEN1_SIZE,
      hidden2Size: NN_HIDDEN2_SIZE,
      outputSize: NN_OUTPUT_SIZE,
      params: roundedParams,
    };
  }

  /**
   * Clears recurrent hidden state and cached activations before starting a fresh episode.
   */
  resetMemory(): void {
    this.recurrent.fill(0);
    this.l1Input.fill(0);
    this.lastActivations.inputs.fill(0);
    this.lastActivations.hidden1.fill(0);
    this.lastActivations.hidden2.fill(0);
    this.lastActivations.outputs.fill(0);
  }

  /**
   * Runs one recurrent forward pass with zero heap allocations.
   * Returns a reference to `this.lastActivations.outputs` (Float32Array of length 12).
   */
  forward(inputs: Float32Array): Float32Array {
    const l1In = this.l1Input;
    const inAct = this.lastActivations.inputs;
    const rec = this.recurrent;
    const h1 = this.lastActivations.hidden1;
    const h2 = this.lastActivations.hidden2;
    const out = this.lastActivations.outputs;

    const w1 = this.w1;
    const b1 = this.b1;
    const w2 = this.w2;
    const b2 = this.b2;
    const w3 = this.w3;
    const b3 = this.b3;

    // Assemble concatenated input [inputs(32) | prevRecurrent(8)]
    for (let i = 0; i < NN_INPUT_SIZE; i++) {
      const v = inputs[i];
      inAct[i] = v;
      l1In[i] = v;
    }
    for (let i = 0; i < NN_RECURRENT_SIZE; i++) {
      l1In[NN_INPUT_SIZE + i] = rec[i];
    }

    // Layer 1: 40 -> 32 (tanh), inner loop unrolled by 8 (40 = 5 * 8)
    for (let j = 0; j < NN_HIDDEN1_SIZE; j++) {
      let sum = b1[j];
      const row = j * L1_IN_SIZE;
      for (let i = 0; i < L1_IN_SIZE; i += 8) {
        const r = row + i;
        sum +=
          w1[r] * l1In[i] +
          w1[r + 1] * l1In[i + 1] +
          w1[r + 2] * l1In[i + 2] +
          w1[r + 3] * l1In[i + 3] +
          w1[r + 4] * l1In[i + 4] +
          w1[r + 5] * l1In[i + 5] +
          w1[r + 6] * l1In[i + 6] +
          w1[r + 7] * l1In[i + 7];
      }
      h1[j] = Math.tanh(sum);
    }

    // Layer 2: 32 -> 24 (tanh), inner loop unrolled by 8 (32 = 4 * 8)
    for (let j = 0; j < NN_HIDDEN2_SIZE; j++) {
      let sum = b2[j];
      const row = j * NN_HIDDEN1_SIZE;
      for (let i = 0; i < NN_HIDDEN1_SIZE; i += 8) {
        const r = row + i;
        sum +=
          w2[r] * h1[i] +
          w2[r + 1] * h1[i + 1] +
          w2[r + 2] * h1[i + 2] +
          w2[r + 3] * h1[i + 3] +
          w2[r + 4] * h1[i + 4] +
          w2[r + 5] * h1[i + 5] +
          w2[r + 6] * h1[i + 6] +
          w2[r + 7] * h1[i + 7];
      }
      h2[j] = Math.tanh(sum);
    }

    // Leaky Elman recurrent update from first 8 neurons of hidden2
    for (let i = 0; i < NN_RECURRENT_SIZE; i++) {
      rec[i] = RECURRENT_NEW_WEIGHT * h2[i] + RECURRENT_DECAY_WEIGHT * rec[i];
    }

    // Layer 3: 24 -> 12 ([0..3]: tanh, [4..11]: sigmoid), inner loop unrolled by 8 (24 = 3 * 8)
    for (let j = 0; j < 4; j++) {
      let sum = b3[j];
      const row = j * NN_HIDDEN2_SIZE;
      for (let i = 0; i < NN_HIDDEN2_SIZE; i += 8) {
        const r = row + i;
        sum +=
          w3[r] * h2[i] +
          w3[r + 1] * h2[i + 1] +
          w3[r + 2] * h2[i + 2] +
          w3[r + 3] * h2[i + 3] +
          w3[r + 4] * h2[i + 4] +
          w3[r + 5] * h2[i + 5] +
          w3[r + 6] * h2[i + 6] +
          w3[r + 7] * h2[i + 7];
      }
      out[j] = Math.tanh(sum);
    }

    for (let j = 4; j < NN_OUTPUT_SIZE; j++) {
      let sum = b3[j];
      const row = j * NN_HIDDEN2_SIZE;
      for (let i = 0; i < NN_HIDDEN2_SIZE; i += 8) {
        const r = row + i;
        sum +=
          w3[r] * h2[i] +
          w3[r + 1] * h2[i + 1] +
          w3[r + 2] * h2[i + 2] +
          w3[r + 3] * h2[i + 3] +
          w3[r + 4] * h2[i + 4] +
          w3[r + 5] * h2[i + 5] +
          w3[r + 6] * h2[i + 6] +
          w3[r + 7] * h2[i + 7];
      }
      out[j] = 1.0 / (1.0 + Math.exp(-sum));
    }

    return out;
  }

  /**
   * Returns a deep copy of this network's weights with freshly reset recurrent memory.
   */
  clone(): NeuralNet {
    return new NeuralNet(this.params);
  }

  /**
   * Produces a mutated offspring without modifying the parent network.
   * Uses Box-Muller Gaussian perturbation plus a 2% structural exploration chance
   * (1% sign-flip, 1% weight reset) among mutated weights, clamped to [-6, 6].
   */
  mutate(sigma: number, mutationRate: number, rng: () => number = Math.random): NeuralNet {
    const childParams = new Float32Array(this.params);
    const resetScale = Math.max(0.25, sigma * 1.5);

    for (let i = 0; i < TOTAL_PARAMS; i++) {
      if (rng() < mutationRate) {
        const exploreRoll = rng();
        let val = childParams[i];
        if (exploreRoll < 0.01) {
          // Occasional sign-flip for escaping symmetrical local optima
          val = -val;
        } else if (exploreRoll < 0.02) {
          // Occasional weight reset for structural exploration
          val = gaussianRandom(rng) * resetScale;
        } else {
          // Standard Gaussian perturbation
          val += gaussianRandom(rng) * sigma;
        }
        childParams[i] = clampWeight(val);
      }
    }

    return new NeuralNet(childParams);
  }

  /**
   * Combines two parent networks using either neuron-preserving layer-wise crossover (40%)
   * or parameter-wise uniform + simulated binary/blend crossover (60%).
   */
  static crossover(a: NeuralNet, b: NeuralNet, rng: () => number = Math.random): NeuralNet {
    const pa = a.params;
    const pb = b.params;
    const childParams = new Float32Array(TOTAL_PARAMS);

    if (rng() < 0.4) {
      // Layer-wise / neuron-row crossover to preserve co-adapted synaptic detectors
      const copyNeuronRow = (
        wOffset: number,
        bOffset: number,
        inSize: number,
        outSize: number
      ): void => {
        for (let j = 0; j < outSize; j++) {
          const rowStart = wOffset + j * inSize;
          const mode = rng();
          if (mode < 0.4) {
            // Inherit whole neuron from parent A
            for (let i = 0; i < inSize; i++) {
              childParams[rowStart + i] = pa[rowStart + i];
            }
            childParams[bOffset + j] = pa[bOffset + j];
          } else if (mode < 0.8) {
            // Inherit whole neuron from parent B
            for (let i = 0; i < inSize; i++) {
              childParams[rowStart + i] = pb[rowStart + i];
            }
            childParams[bOffset + j] = pb[bOffset + j];
          } else {
            // Smooth linear blend across the neuron
            const alpha = rng();
            const invAlpha = 1.0 - alpha;
            for (let i = 0; i < inSize; i++) {
              childParams[rowStart + i] = clampWeight(
                alpha * pa[rowStart + i] + invAlpha * pb[rowStart + i]
              );
            }
            childParams[bOffset + j] = clampWeight(
              alpha * pa[bOffset + j] + invAlpha * pb[bOffset + j]
            );
          }
        }
      };

      copyNeuronRow(W1_OFFSET, B1_OFFSET, L1_IN_SIZE, NN_HIDDEN1_SIZE);
      copyNeuronRow(W2_OFFSET, B2_OFFSET, NN_HIDDEN1_SIZE, NN_HIDDEN2_SIZE);
      copyNeuronRow(W3_OFFSET, B3_OFFSET, NN_HIDDEN2_SIZE, NN_OUTPUT_SIZE);
    } else {
      // Parameter-wise uniform + BLX/SBX blend crossover
      for (let i = 0; i < TOTAL_PARAMS; i++) {
        const mode = rng();
        if (mode < 0.25) {
          childParams[i] = pa[i];
        } else if (mode < 0.5) {
          childParams[i] = pb[i];
        } else {
          // Simulated binary / BLX-0.15 blend
          const alpha = -0.15 + rng() * 1.3;
          childParams[i] = clampWeight(alpha * pa[i] + (1.0 - alpha) * pb[i]);
        }
      }
    }

    return new NeuralNet(childParams);
  }

  /**
   * Returns zero-copy Float32Array subarray views into `params` for the three weight matrices
   * (row-major by output neuron: w1[j*40+i], w2[j*32+i], w3[j*24+i]).
   */
  getLayerWeights(): { w1: Float32Array; w2: Float32Array; w3: Float32Array } {
    return {
      w1: this.w1,
      w2: this.w2,
      w3: this.w3,
    };
  }
}
