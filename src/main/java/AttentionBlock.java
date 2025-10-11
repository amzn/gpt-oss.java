import java.util.stream.IntStream;

/**
 * GPT-OSS Attention Block Implementation.
 */
public class AttentionBlock {

    private final int layerIdx;
    private final int slidingWindow;
    private final RotaryEmbedding rope;
    private final float smScale;
    private final int headDim;
    private final int numAttentionHeads;
    private final int numKeyValueHeads;
    private final int qSize;
    private final int kSize;
    private final int vSize;
    private final int qkvDim;
    private final int qMult;
    private final int hiddenSize;
    
    public AttentionBlock(GPTConfig config, int layerIdx) {
        this.layerIdx = layerIdx;
        // Alternating pattern: even layers use sliding window, odd layers are dense
        this.slidingWindow = (layerIdx % 2 == 0) ? config.slidingWindow : 0;
        this.rope = new RotaryEmbedding(
                config.headDim,
                config.ropeTheta,
                config.initialContextLength,
                config.ropeScalingFactor,
                config.ropeNtkAlpha,
                config.ropeNtkBeta
        );
        this.smScale = (float) (1.0 / Math.sqrt(config.headDim));
        this.headDim = config.headDim;
        this.numAttentionHeads = config.numAttentionHeads;
        this.numKeyValueHeads = config.numKeyValueHeads;
        this.qSize = config.numAttentionHeads * config.headDim;
        this.kSize = config.numKeyValueHeads * config.headDim;
        this.vSize = config.numKeyValueHeads * config.headDim;
        this.qkvDim = qSize + kSize + vSize;
        this.qMult = config.numAttentionHeads / config.numKeyValueHeads;
        this.hiddenSize = config.hiddenSize;
    }

    private float[] rmsNorm(float[] x, float[] scale) {
        final int hiddenSize = scale.length;
        final float[] out = new float[x.length];
        int numTokens = x.length / hiddenSize;
        for (int t = 0; t < numTokens; t++) {
            int offset = t * hiddenSize;
            float sumSq = 0.0f;
            for (int i = 0; i < hiddenSize; i++) {
                float v = x[offset + i];
                sumSq += v * v;
            }
            float rms = (float) Math.sqrt(sumSq / hiddenSize + 1e-5f);
            float inv = 1.0f / rms;
            for (int i = 0; i < hiddenSize; i++) {
                out[offset + i] = x[offset + i] * inv * scale[i];
            }
        }
        return out;
    }

    /**
     * Scaled Dot-Product Attention.
     */
    private float[] sdpa(float[] Q, KVCache kvCache, float[] sinks, int numTokens, int totalSeqLen) {
        float[] output = new float[numTokens * numAttentionHeads * headDim];
        
        IntStream.range(0, numKeyValueHeads)
            .parallel()
            .forEach(kvHead -> {
                for (int qIdx = 0; qIdx < qMult; qIdx++) {
                    int headIdx = kvHead * qMult + qIdx;
                    
                    for (int i = 0; i < numTokens; i++) {
                        int queryPos = totalSeqLen - numTokens + i;
                        float[] scores = new float[totalSeqLen + 1];
                        
                        // Compute attention scores
                        for (int j = 0; j < totalSeqLen; j++) {
                            float score = 0.0f;
                            float[] cachedKey = kvCache.getKeyAt(j);
                            
                            for (int d = 0; d < headDim; d++) {
                                int qPos = i * numKeyValueHeads * qMult * headDim + kvHead * qMult * headDim + qIdx * headDim + d;
                                int kPos = kvHead * headDim + d;
                                score += Q[qPos] * cachedKey[kPos];
                            }
                            scores[j] = score * smScale;
                        }
                        
                        // Add sink
                        scores[totalSeqLen] = sinks[headIdx];
                        
                        // Apply causal mask
                        for (int j = queryPos + 1; j < totalSeqLen; j++) {
                            scores[j] = Float.NEGATIVE_INFINITY;
                        }
                        
                        // Apply sliding window mask
                        if (slidingWindow > 0) {
                            for (int j = 0; j < Math.max(0, queryPos - slidingWindow); j++) {
                                scores[j] = Float.NEGATIVE_INFINITY;
                            }
                        }
                        
                        // Softmax
                        float maxScore = Float.NEGATIVE_INFINITY;
                        for (float score : scores) {
                            maxScore = Math.max(maxScore, score);
                        }
                        
                        float sumExp = 0.0f;
                        for (int j = 0; j < scores.length; j++) {
                            scores[j] = (float) Math.exp(scores[j] - maxScore);
                            sumExp += scores[j];
                        }
                        
                        for (int j = 0; j < scores.length; j++) {
                            scores[j] /= sumExp;
                        }
                        
                        // Compute weighted sum
                        final int finalI = i;
                        IntStream.range(0, headDim)
                            .parallel()
                            .forEach(d -> {
                                float sum = 0.0f;
                                for (int j = 0; j < totalSeqLen; j++) {
                                    float[] cachedValue = kvCache.getValueAt(j);
                                    int vPos = kvHead * headDim + d;
                                    sum += scores[j] * cachedValue[vPos];
                                }
                                int outPos = finalI * numAttentionHeads * headDim + headIdx * headDim + d;
                                output[outPos] = sum;
                            });
                    }
                }
            });
        
        return output;
    }

    /**
     * Forward pass through attention block.
     *
     * @param x         Input hidden states [numTokens, hiddenSize]
     * @param weights   Model weights for this layer
     * @param numTokens Number of tokens in current batch
     * @param kvCache   Key-value cache for attention
     * @return Output hidden states with residual connection
     */
    public float[] forward(float[] x, TransformerWeights weights, int numTokens, KVCache kvCache) {
        // Validate input dimensions
        int actualNumTokens = x.length / hiddenSize;
        if (actualNumTokens != numTokens) {
            throw new IllegalArgumentException("Token count mismatch: expected " + numTokens + ", got " + actualNumTokens);
        }

        // 1. Pre-attention RMS normalization
        float[] normed = rmsNorm(x, weights.attnNormScale[layerIdx]);

        // 2. QKV projection: hidden_size -> qkv_dim (4096 + 512 + 512 = 5120)
        float[] qkv = new float[numTokens * qkvDim];
        for (int i = 0; i < numTokens; i++) {
            float[] tokenHidden = new float[hiddenSize];
            System.arraycopy(normed, i * hiddenSize, tokenHidden, 0, hiddenSize);

            float[] qkvSingleToken = ParallelMatMul.matmul(tokenHidden, weights.qkv[layerIdx], hiddenSize, qkvDim);
            System.arraycopy(qkvSingleToken, 0, qkv, i * qkvDim, qkvDim);
        }

        // 3. Split QKV into separate Q, K, V tensors and add bias
        float[] q = new float[numTokens * qSize];
        float[] k = new float[numTokens * kSize];
        float[] v = new float[numTokens * vSize];

        for (int t = 0; t < numTokens; t++) {
            int srcOffset = t * qkvDim;
            System.arraycopy(qkv, srcOffset, q, t * qSize, qSize);
            System.arraycopy(qkv, srcOffset + qSize, k, t * kSize, kSize);
            System.arraycopy(qkv, srcOffset + qSize + kSize, v, t * vSize, vSize);
            
            // Add bias
            for (int i = 0; i < qSize; i++) {
                q[t * qSize + i] += weights.qkvBias[layerIdx][i];
            }
            for (int i = 0; i < kSize; i++) {
                k[t * kSize + i] += weights.qkvBias[layerIdx][qSize + i];
            }
            for (int i = 0; i < vSize; i++) {
                v[t * vSize + i] += weights.qkvBias[layerIdx][qSize + kSize + i];
            }
        }

        // 4. Reshape Q for Grouped Multi-Query Attention: [tokens, kv_heads, q_mult, head_dim]
        float[] qReshaped = new float[numTokens * numKeyValueHeads * qMult * headDim];

        for (int t = 0; t < numTokens; t++) {
            for (int kvHead = 0; kvHead < numKeyValueHeads; kvHead++) {
                for (int qIdx = 0; qIdx < qMult; qIdx++) {
                    for (int d = 0; d < headDim; d++) {
                        int srcPos = t * qSize + (kvHead * qMult + qIdx) * headDim + d;
                        int dstPos = t * numKeyValueHeads * qMult * headDim +
                                kvHead * qMult * headDim + qIdx * headDim + d;
                        qReshaped[dstPos] = q[srcPos];
                    }
                }
            }
        }

        // 5. Apply Rotary Positional Embedding (RoPE)
        float[][] rotated = rope.forward(qReshaped, k, numTokens, kvCache.getCurrentPos());
        qReshaped = rotated[0];
        k = rotated[1];

        // 6. Update KV cache with new keys and values
        kvCache.update(k, v, numTokens);

        // 7. Compute scaled dot-product attention
        int totalSeqLen = kvCache.getCurrentPos();
        float[] attnOut = sdpa(qReshaped, kvCache, weights.attnSinks[layerIdx], numTokens, totalSeqLen);

        // 8. Output projection: attention_dim -> hidden_size
        float[] output = new float[numTokens * hiddenSize];
        for (int i = 0; i < numTokens; i++) {
            float[] tokenAttn = new float[numAttentionHeads * headDim];
            System.arraycopy(attnOut, i * numAttentionHeads * headDim, tokenAttn, 0, numAttentionHeads * headDim);

            float[] projected = ParallelMatMul.matmul(tokenAttn, weights.wo[layerIdx], numAttentionHeads * headDim, hiddenSize);

            // 9. Add output bias and residual connection
            for (int j = 0; j < hiddenSize; j++) {
                output[i * hiddenSize + j] = x[i * hiddenSize + j] + projected[j] + weights.oBias[layerIdx][j];
            }
        }

        return output;
    }
}