import com.knuddels.jtokkit.Encodings;
import com.knuddels.jtokkit.api.Encoding;
import com.knuddels.jtokkit.api.EncodingRegistry;
import com.knuddels.jtokkit.api.EncodingType;
import com.knuddels.jtokkit.api.IntArrayList;

import java.util.Random;

/**
 * GPT-OSS-20B inference engine optimized for CPU execution.
 */
public class ModelInference {

    private final GPTConfig config;
    private final TransformerWeights weights;
    private final AttentionBlock[] attentionBlocks;
    private final MLPBlock[] mlpBlocks;
    private final KVCache[] kvCaches;
    private final Random random;
    private final Encoding tokenizer;
    private boolean debug = true;
    private boolean kvCacheInitialized = false;
    private final float[] embeddingBuffer;
    private final float[] normBuffer;
    private final float[] logitsBuffer;

    public ModelInference(String modelPath, String modelSize) {
        this.config = new GPTConfig(modelSize);
        this.weights = ModelBinLoader.loadModelBin(modelPath, config);
        this.attentionBlocks = new AttentionBlock[config.numHiddenLayers];
        this.mlpBlocks = new MLPBlock[config.numHiddenLayers];
        this.kvCaches = new KVCache[config.numHiddenLayers];
        this.random = new Random();
        EncodingRegistry registry = Encodings.newDefaultEncodingRegistry();
        this.tokenizer = registry.getEncoding(EncodingType.O200K_BASE);
        for (int i = 0; i < config.numHiddenLayers; i++) {
            attentionBlocks[i] = new AttentionBlock(config, i);
            mlpBlocks[i] = new MLPBlock(config);
        }
        this.embeddingBuffer = new float[config.hiddenSize];
        this.normBuffer = new float[config.hiddenSize];
        this.logitsBuffer = new float[config.vocabSize];
    }

    private float[] rmsNorm(float[] x, int offset, int length, float[] scale) {
        float sum = 0.0f;
        for (int i = 0; i < length; i++) {
            float val = x[offset + i];
            sum += val * val;
        }
        float rms = (float) Math.sqrt(sum / length + 1e-5f);
        float inv = 1.0f / rms;
        for (int i = 0; i < length; i++) {
            normBuffer[i] = x[offset + i] * inv * scale[i];
        }
        return normBuffer;
    }

    private float[] forward(float[] x, int numTokens) {
        // Apply transformer blocks
        for (int layer = 0; layer < config.numHiddenLayers; layer++) {
            x = attentionBlocks[layer].forward(x, weights, numTokens, kvCaches[layer]);
            x = mlpBlocks[layer].forward(x, weights, layer);
        }

        int lastTokenOffset = (numTokens == 1) ? 0 : (numTokens - 1) * config.hiddenSize;
        return rmsNorm(x, lastTokenOffset, config.hiddenSize, weights.normScale);
    }

    public void generate(String prompt, int maxTokens, float temperature, int[] stopTokens, boolean multiTurnEnabled) {
        int[] promptTokens = encode(prompt);

        if (!kvCacheInitialized) {
            for (int i = 0; i < config.numHiddenLayers; i++) {
                kvCaches[i] = new KVCache(Math.max(config.initialContextLength, promptTokens.length + maxTokens),
                        config.numKeyValueHeads, config.headDim);
            }
            kvCacheInitialized = true;
        }
        if (!multiTurnEnabled) {
            // Reset KV caches in generate mode
            for (KVCache cache : kvCaches) {
                cache.reset();
            }
        }

        print("Input: %s\nEncoded tokens: %s", prompt, java.util.Arrays.toString(promptTokens));
        print("Processing prompt with %d tokens...", promptTokens.length);

        // Prefill phase
        long prefillStart = System.nanoTime();

        // Embedding
        float[] x = new float[promptTokens.length * config.hiddenSize];
        for (int i = 0; i < promptTokens.length; i++) {
            System.arraycopy(weights.embeddingWeight, promptTokens[i] * config.hiddenSize, x, i * config.hiddenSize, config.hiddenSize);
        }

        float[] lastTokenHidden = forward(x, promptTokens.length);

        long prefillEnd = System.nanoTime();
        double prefillTime = (prefillEnd - prefillStart) / 1_000_000_000.0;

        // Generate phase
        long generateStart = System.nanoTime();

        int totalTokens = 0;
        boolean stopped = false;

        for (int step = 0; step < maxTokens && !stopped; step++) {
            ParallelMatMul.matmul(lastTokenHidden, weights.unembeddingWeight, config.hiddenSize, config.vocabSize, logitsBuffer);
            int nextToken = sample(logitsBuffer, temperature);

            for (int stopToken : stopTokens) {
                if (nextToken == stopToken) {
                    stopped = true;
                    break;
                }
            }

            if (!stopped) {
                System.out.print(decode(nextToken));
                totalTokens++;
                System.arraycopy(weights.embeddingWeight, nextToken * config.hiddenSize, embeddingBuffer, 0, config.hiddenSize);
                lastTokenHidden = forward(embeddingBuffer, 1);
            }
        }

        // Calculate and display performance metrics
        long generateEnd = System.nanoTime();
        double generateTime = (generateEnd - generateStart) / 1_000_000_000.0;
        double tokensPerSecond = totalTokens / generateTime;
        double prefillTokensPerSecond = promptTokens.length / prefillTime;

        print("\n--- Performance Metrics ---");
        print("Prefill: %d tokens in %.3f seconds (%.3f tokens/s)",
                promptTokens.length, prefillTime, prefillTokensPerSecond);
        print("Generate: %d tokens in %.3f seconds (%.3f tokens/s)",
                totalTokens, generateTime, tokensPerSecond);
    }

    private int sample(float[] logits, float temperature) {
        if (temperature == 0.0f) {
            // Greedy sampling
            int maxIdx = 0;
            float maxVal = logits[0];
            for (int i = 1; i < logits.length; i++) {
                if (logits[i] > maxVal) {
                    maxVal = logits[i];
                    maxIdx = i;
                }
            }
            return maxIdx;
        }

        // Temperature sampling
        // Apply temperature scaling
        for (int i = 0; i < logits.length; i++) {
            logits[i] /= temperature;
        }

        // Softmax with numerical stability
        float maxLogit = Float.NEGATIVE_INFINITY;
        for (float logit : logits) {
            maxLogit = Math.max(maxLogit, logit);
        }

        float sum = 0.0f;
        for (int i = 0; i < logits.length; i++) {
            logits[i] = (float) Math.exp(logits[i] - maxLogit);
            sum += logits[i];
        }

        // Sample from distribution
        float r = random.nextFloat() * sum;
        float cumSum = 0.0f;
        for (int i = 0; i < logits.length; i++) {
            cumSum += logits[i];
            if (r <= cumSum) {
                return i;
            }
        }
        return logits.length - 1;
    }

    /**
     * Encode text to token IDs using O200K_BASE tokenizer
     */
    public int[] encode(String text) {
        IntArrayList encoded = tokenizer.encode(text);
        return encoded.toArray();
    }

    /**
     * Decode token ID to text using O200K_BASE tokenizer
     */
    public String decode(int token) {
        if (token < 200000) {
            IntArrayList list = new IntArrayList(1);
            list.add(token);
            return tokenizer.decode(list);
        } else {
            // com.knuddels:jtokkit:1.1.0 now supports O200K_base, but gpt-oss uses O200K_harmony,
            // hardcode some tokens
            return switch (token) {
                case 200002 -> "<|return|>";
                case 200003 -> "<|constrain|>";
                case 200005 -> "<|channel|>";
                case 200006 -> "<|start|>";
                case 200007 -> "<|end|>";
                case 200008 -> "<|message|>";
                case 200012 -> "<|call|>";
                default -> "<|reserved_" + token + "|>";
            };
        }
    }

    public void close() {
        if (weights != null && weights.arena != null) {
            weights.arena.close();
        }
    }

    public void setDebug(boolean debug) {
        this.debug = debug;
    }

    private void print(String log) {
        if (debug) {
            System.out.println(log);
        }
    }

    private void print(String format, Object... args) {
        if (debug) {
            System.out.println(String.format(format, args));
        }
    }
}