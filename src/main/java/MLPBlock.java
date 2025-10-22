import java.lang.foreign.MemorySegment;
import java.util.Arrays;

/**
 * GPT-OSS Mixture-of-Experts (MoE) MLP block implementation.
 * <p>
 * Supports both single-token and multi-token processing with per-token expert routing.
 */
public class MLPBlock {

    private final GPTConfig config;

    public MLPBlock(GPTConfig config) {
        this.config = config;
    }

    private float[] rmsNormSingleToken(float[] x, float[] scale) {
        final int hiddenSize = scale.length;
        final float[] out = new float[hiddenSize];
        float sumSq = 0.0f;
        for (int i = 0; i < hiddenSize; i++) {
            float v = x[i];
            sumSq += v * v;
        }
        float rms = (float) Math.sqrt(sumSq / hiddenSize + 1e-5f);
        float inv = 1.0f / rms;
        for (int i = 0; i < hiddenSize; i++) {
            out[i] = x[i] * inv * scale[i];
        }
        return out;
    }

    private float[] swiglu(float[] x, float limit) {
        float[] result = new float[x.length / 2];
        for (int i = 0; i < result.length; i++) {
            float xGlu = Math.min(x[i * 2], limit);
            float xLinear = Math.max(Math.min(x[i * 2 + 1], limit), -limit);
            float outGlu = xGlu * (1.0f / (1.0f + (float) Math.exp(-1.702F * xGlu)));
            result[i] = outGlu * (xLinear + 1.0f);
        }
        return result;
    }

    private float[] softmax(final float[] v) {
        final int n = v.length;
        final float[] out = new float[n];
        float max = Float.NEGATIVE_INFINITY;
        for (float vv : v) {
            if (vv > max) {
                max = vv;
            }
        }
        float sum = 0.0f;
        for (int i = 0; i < n; i++) {
            float e = (float) Math.exp(v[i] - max);
            out[i] = e;
            sum += e;
        }
        if (sum == 0.0f) {
            // fallback to uniform
            float u = 1.0f / n;
            Arrays.fill(out, u);
            return out;
        }
        float inv = 1.0f / sum;
        for (int i = 0; i < n; i++) {
            out[i] *= inv;
        }
        return out;
    }

    private int[] topK(float[] scores, int k) {
        final int n = scores.length;
        int[] idx = new int[k];
        float[] vals = new float[k];
        Arrays.fill(idx, -1);
        Arrays.fill(vals, Float.NEGATIVE_INFINITY);
        for (int i = 0; i < n; i++) {
            float s = scores[i];
            for (int j = 0; j < k; j++) {
                if (s > vals[j] || (s == vals[j] && i < idx[j])) {
                    // shift
                    for (int l = k - 1; l > j; l--) {
                        vals[l] = vals[l - 1];
                        idx[l] = idx[l - 1];
                    }
                    vals[j] = s;
                    idx[j] = i;
                    break;
                }
            }
        }
        return idx;
    }

    /**
     * Forward for sequence of tokens.
     *
     * @param x        sequence of tokens with shape [numTokens * hiddenSize]
     * @param weights  TransformerWeights containing required per-layer weights and biases
     * @param layerIdx which layer
     * @return updated hidden vectors after MLP+residual (same shape as input)
     */
    public float[] forward(float[] x, TransformerWeights weights, int layerIdx) {
        final int hiddenSize = config.hiddenSize;
        final int numTokens = x.length / hiddenSize;
        if (x.length % hiddenSize != 0)
            throw new IllegalArgumentException("Input length must be multiple of hiddenSize");

        if (numTokens == 1) {
            return forwardSingleToken(x, weights, layerIdx);
        } else {
            float[] result = new float[x.length];

            // Process each token independently
            for (int tokenIdx = 0; tokenIdx < numTokens; tokenIdx++) {
                int offset = tokenIdx * hiddenSize;

                // Extract single token
                float[] tokenInput = new float[hiddenSize];
                System.arraycopy(x, offset, tokenInput, 0, hiddenSize);

                // Process single token
                float[] tokenOutput = forwardSingleToken(tokenInput, weights, layerIdx);

                // Copy back to result
                System.arraycopy(tokenOutput, 0, result, offset, hiddenSize);
            }

            return result;
        }
    }

    /**
     * Forward for single-token vector.
     */
    public float[] forwardSingleToken(float[] x, TransformerWeights weights, int layerIdx) {
        final int hiddenSize = config.hiddenSize;
        final int intermediateSize = config.intermediateSize;

        // 1. RMSNorm
        float[] normed = rmsNormSingleToken(x, weights.mlpNormScale[layerIdx]);
        float[] shuffledNormed = partitionEvenOdd(normed);

        // 2. Gate logits (per-expert) for this token
        float[] gateLogits = ParallelMatMul.matmul(normed, weights.mlpGateWeight[layerIdx], hiddenSize, config.numExperts);
        float[] gateBias = weights.mlpGateBias[layerIdx];
        for (int e = 0; e < config.numExperts; e++) {
            gateLogits[e] += gateBias != null && e < gateBias.length ? gateBias[e] : 0.0f;
        }

        // 3. Select top-k experts and compute weights
        final int k = config.expertsPerToken;
        int[] topk = topK(gateLogits, k);
        float[] topkScores = new float[k];
        for (int i = 0; i < k; i++) {
            topkScores[i] = gateLogits[topk[i]];
        }
        float[] topkWeights = softmax(topkScores);

        // 4. Process all experts in parallel and accumulate weighted output
        float[] accumulatedOut = new float[hiddenSize];
        MemorySegment allExpertsMlp1 = weights.mlp1Weight[layerIdx];
        MemorySegment allExpertsMlp2 = weights.mlp2Weight[layerIdx];
        float[] mlp1Scales = weights.mlp1Scales[layerIdx];
        float[] mlp2Scales = weights.mlp2Scales[layerIdx];
        float[] mlp1BiasAll = weights.mlp1Bias[layerIdx];
        float[] mlp2BiasAll = weights.mlp2Bias[layerIdx];

        Arrays.stream(topk).parallel().forEach(expertIdx -> {
            int ei = -1;
            for (int i = 0; i < k; i++) {
                if (topk[i] == expertIdx) {
                    ei = i;
                    break;
                }
            }
            if (ei == -1) return;

            final float routingWeight = topkWeights[ei];

            // MLP1: (hidden -> intermediate*2)
            float[] mlp1Out = ParallelMatMul.matmulMXFP4ExpertVec(shuffledNormed, allExpertsMlp1, expertIdx, intermediateSize * 2, hiddenSize, mlp1Scales);

            // Add MLP1 bias
            final int biasStart = expertIdx * intermediateSize * 2;
            for (int i = 0; i < mlp1Out.length; i++) {
                mlp1Out[i] += mlp1BiasAll[biasStart + i];
            }

            // SwiGLU:
            float[] activated = swiglu(mlp1Out, config.swigluLimit);

            // MLP2: (intermediate -> hidden)
            float[] shuffledActivated = partitionEvenOdd(activated);
            float[] mlp2Out = ParallelMatMul.matmulMXFP4ExpertVec(shuffledActivated, allExpertsMlp2, expertIdx, hiddenSize, intermediateSize, mlp2Scales);

            // Weighted accumulation with synchronization
            final int biasStart2 = expertIdx * hiddenSize;
            synchronized (accumulatedOut) {
                for (int i = 0; i < hiddenSize; i++) {
                    accumulatedOut[i] += routingWeight * (mlp2Out[i] + mlp2BiasAll[biasStart2 + i]);
                }
            }
        });

        // 5. Residual: x + accumulatedOut (in-place)
        for (int i = 0; i < hiddenSize; i++) {
            accumulatedOut[i] += x[i];
        }
        return accumulatedOut;
    }

    /**
     * Rearranges input vector to match MXFP4 weight unpacking pattern for efficient vectorized multiplication.
     *
     * <p><strong>Why This Is Needed:</strong>
     * MXFP4 weights are stored as 4-bit values packed 2 per byte. When unpacked using Java Vector API's
     * ByteVector.rearrange(), they naturally separate into even/odd indexed weight vectors:
     * - loWeights: w0, w2, w4, w6, ... (even-indexed weights)
     * - hiWeights: w1, w3, w5, w7, ... (odd-indexed weights)
     *
     * <p><strong>Input Transformation (128-bit vector example, 4 floats per vector):</strong>
     * <pre>
     * Input:  [x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, ...]
     * Output: [x0, x2, x4, x6, x1, x3, x5, x7, x8, x10, x12, x14, x9, x11, x13, x15, ...]
     *          └─── even ────┘ └─── odd ────┘ └──── even ─────┘ └──── odd ─────┘
     * </pre>
     *
     * <p><strong>Vectorized Processing:</strong>
     * - vLoVec = [x0, x2, x4, x6] multiplies with loWeights = [w0, w2, w4, w6]
     * - vHiVec = [x1, x3, x5, x7] multiplies with hiWeights = [w1, w3, w5, w7]
     *
     * @param input Original input vector
     * @return Rearranged vector with even/odd elements grouped by vector lanes
     */
    public static float[] partitionEvenOdd(float[] input) {
        float[] result = new float[input.length];
        int laneSize = ParallelMatMul.F_SPECIES.length();
        for (int base = 0; base < input.length; base += (laneSize * 2)) {
            for (int i = 0; i < laneSize; i++) {
                result[base + i] = input[base + i * 2]; // even indices
                result[base + i + laneSize] = input[base + i * 2 + 1]; // odd indices
            }
        }
        return result;
    }
}
