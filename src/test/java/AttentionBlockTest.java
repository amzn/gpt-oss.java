import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.BeforeEach;
import static org.junit.jupiter.api.Assertions.*;

public class AttentionBlockTest {

    private GPTConfig config;
    private AttentionBlock attentionBlock;
    private TransformerWeights weights;
    private KVCache kvCache;

    @BeforeEach
    public void setUp() {
        config = new GPTConfig("20B");
        config.hiddenSize = 64;
        config.headDim = 16;
        config.numAttentionHeads = 4;
        config.numKeyValueHeads = 2;
        config.slidingWindow = 32;
        config.ropeTheta = 10000.0f;
        config.initialContextLength = 128;
        config.ropeScalingFactor = 1.0f;
        config.ropeNtkAlpha = 1;
        config.ropeNtkBeta = 32;

        attentionBlock = new AttentionBlock(config, 0);
        weights = createMockWeights();
        kvCache = new KVCache(128, config.numKeyValueHeads, config.headDim);
    }

    private TransformerWeights createMockWeights() {
        TransformerWeights w = new TransformerWeights();
        
        // Initialize attention weights for multiple layers (support up to 2 layers for testing)
        int numLayers = 2;
        w.attnNormScale = new float[numLayers][config.hiddenSize];
        w.qkv = new float[numLayers][];
        w.qkvBias = new float[numLayers][];
        w.attnSinks = new float[numLayers][config.numAttentionHeads];
        w.wo = new float[numLayers][];
        w.oBias = new float[numLayers][config.hiddenSize];

        int qkvDim = config.numAttentionHeads * config.headDim + 
                     2 * config.numKeyValueHeads * config.headDim;

        for (int layer = 0; layer < numLayers; layer++) {
            // Fill with test values
            for (int i = 0; i < config.hiddenSize; i++) {
                w.attnNormScale[layer][i] = 1.0f;
                w.oBias[layer][i] = 0.1f;
            }

            w.qkv[layer] = new float[config.hiddenSize * qkvDim];
            w.qkvBias[layer] = new float[qkvDim];
            w.wo[layer] = new float[config.numAttentionHeads * config.headDim * config.hiddenSize];

            // Initialize with small random-like values
            for (int i = 0; i < w.qkv[layer].length; i++) {
                w.qkv[layer][i] = 0.01f * (i % 10 - 5);
            }
            for (int i = 0; i < w.qkvBias[layer].length; i++) {
                w.qkvBias[layer][i] = 0.001f * (i % 5);
            }
            for (int i = 0; i < w.wo[layer].length; i++) {
                w.wo[layer][i] = 0.01f * ((i * 7) % 10 - 5);
            }
            for (int i = 0; i < config.numAttentionHeads; i++) {
                w.attnSinks[layer][i] = 0.1f;
            }
        }

        return w;
    }

    @Test
    public void testConstructorInitialization() {
        // Test that constructor doesn't throw exceptions
        assertDoesNotThrow(() -> new AttentionBlock(config, 0));
        assertDoesNotThrow(() -> new AttentionBlock(config, 1));
        
        // Test different layer indices work
        AttentionBlock evenLayer = new AttentionBlock(config, 0);
        AttentionBlock oddLayer = new AttentionBlock(config, 1);
        
        assertNotNull(evenLayer);
        assertNotNull(oddLayer);
    }

    @Test
    public void testForwardSingleToken() {
        int numTokens = 1;
        float[] input = new float[numTokens * config.hiddenSize];
        
        // Initialize input with test values
        for (int i = 0; i < input.length; i++) {
            input[i] = 0.1f * (i % 10);
        }

        float[] output = attentionBlock.forward(input, weights, numTokens, kvCache);
        
        assertNotNull(output);
        assertEquals(numTokens * config.hiddenSize, output.length);
        assertEquals(numTokens, kvCache.getCurrentPos());
        
        // Output should not be all zeros
        boolean hasNonZero = false;
        for (float val : output) {
            if (Math.abs(val) > 1e-6) {
                hasNonZero = true;
                break;
            }
        }
        assertTrue(hasNonZero, "Output should contain non-zero values");
    }

    @Test
    public void testSpecificInputOutputValues() {
        // First token: Linear pattern [1.0, 2.0, 3.0, ...]
        int numTokens = 1;
        float[] input1 = new float[numTokens * config.hiddenSize];
        for (int i = 0; i < input1.length; i++) {
            input1[i] = (float) (i + 1);
        }
        
        float[] output1 = attentionBlock.forward(input1, weights, numTokens, kvCache);
        
        // Print first token values for verification
        System.out.println("Token 1 - Input: [" + input1[0] + ", " + input1[1] + ", " + input1[2] + ", " + input1[3] + "]");
        System.out.println("Token 1 - Output: [" + output1[0] + ", " + output1[1] + ", " + output1[2] + ", " + output1[3] + "]");
        
        // Verify first token output differs from input due to attention computation
        assertTrue(Math.abs(output1[0] - input1[0]) > 0.05f, 
            "Token 1 output should differ from input due to attention computation");
        
        // Second token: More diverse pattern with alternating signs and exponential growth
        float[] input2 = new float[numTokens * config.hiddenSize];
        for (int i = 0; i < input2.length; i++) {
            // Pattern: alternating positive/negative with exponential scaling
            float sign = (i % 2 == 0) ? 1.0f : -1.0f;
            float base = (float) Math.pow(1.1, i % 10); // Exponential component
            float trigComponent = (float) Math.sin(i * 0.5); // Trigonometric component
            input2[i] = sign * base + 0.3f * trigComponent;
        }
        
        float[] output2 = attentionBlock.forward(input2, weights, numTokens, kvCache);
        
        // Print second token values for verification
        System.out.println("Token 2 - Input: [" + input2[0] + ", " + input2[1] + ", " + input2[2] + ", " + input2[3] + "]");
        System.out.println("Token 2 - Output: [" + output2[0] + ", " + output2[1] + ", " + output2[2] + ", " + output2[3] + "]");
        
        // Check concrete values for second token
        for (int i = 0; i < input2.length; i++) {
            assertTrue(Math.abs(output2[i] - input2[i]) > 0.01f,
                    "Token 2 output[" + i + "] should differ from input[0] due to attention");
        }
    }

    @Test
    public void testDeterministicOutput() {
        // Test that same input produces same output (deterministic)
        int numTokens = 1;
        float[] input = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f,
                        9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f, 16.0f,
                        17.0f, 18.0f, 19.0f, 20.0f, 21.0f, 22.0f, 23.0f, 24.0f,
                        25.0f, 26.0f, 27.0f, 28.0f, 29.0f, 30.0f, 31.0f, 32.0f,
                        33.0f, 34.0f, 35.0f, 36.0f, 37.0f, 38.0f, 39.0f, 40.0f,
                        41.0f, 42.0f, 43.0f, 44.0f, 45.0f, 46.0f, 47.0f, 48.0f,
                        49.0f, 50.0f, 51.0f, 52.0f, 53.0f, 54.0f, 55.0f, 56.0f,
                        57.0f, 58.0f, 59.0f, 60.0f, 61.0f, 62.0f, 63.0f, 64.0f};
        
        KVCache kvCache1 = new KVCache(128, config.numKeyValueHeads, config.headDim);
        KVCache kvCache2 = new KVCache(128, config.numKeyValueHeads, config.headDim);
        
        float[] output1 = attentionBlock.forward(input.clone(), weights, numTokens, kvCache1);
        float[] output2 = attentionBlock.forward(input.clone(), weights, numTokens, kvCache2);
        
        // Same input should produce same output
        assertArrayEquals(output1, output2, 1e-6f, "Same input should produce identical output");
        
        // Print actual values for manual verification
        System.out.println("\nDeterministic test results:");
        System.out.printf("Input[0-3]: [%.3f, %.3f, %.3f, %.3f]%n", 
            input[0], input[1], input[2], input[3]);
        System.out.printf("Output[0-3]: [%.6f, %.6f, %.6f, %.6f]%n", 
            output1[0], output1[1], output1[2], output1[3]);
    }

    @Test
    public void testForwardMultipleTokens() {
        int numTokens = 3;
        float[] input = new float[numTokens * config.hiddenSize];
        
        // Initialize input with different values per token
        for (int t = 0; t < numTokens; t++) {
            for (int i = 0; i < config.hiddenSize; i++) {
                input[t * config.hiddenSize + i] = 0.1f * (t + 1) * (i % 5);
            }
        }

        float[] output = attentionBlock.forward(input, weights, numTokens, kvCache);
        
        // Print input and output for each token
        for (int t = 0; t < numTokens; t++) {
            int offset = t * config.hiddenSize;
            System.out.printf("Token %d - Input[0-3]: [%.3f, %.3f, %.3f, %.3f]%n", 
                t, input[offset], input[offset+1], input[offset+2], input[offset+3]);
            System.out.printf("Token %d - Output[0-3]: [%.6f, %.6f, %.6f, %.6f]%n", 
                t, output[offset], output[offset+1], output[offset+2], output[offset+3]);
        }
        
        assertNotNull(output);
        assertEquals(numTokens * config.hiddenSize, output.length);
        assertEquals(numTokens, kvCache.getCurrentPos());
        
        // Verify each token's output differs from its input
        for (int t = 0; t < numTokens; t++) {
            int offset = t * config.hiddenSize;
            assertTrue(Math.abs(output[offset] - input[offset]) > 0.01f,
                "Token " + t + " output should differ from input due to attention");
        }
    }

    @Test
    public void testSequentialForwardCalls() {
        // First call with 2 tokens
        int numTokens1 = 2;
        float[] input1 = new float[numTokens1 * config.hiddenSize];
        for (int i = 0; i < input1.length; i++) {
            input1[i] = 0.1f * (i % 7);
        }

        float[] output1 = attentionBlock.forward(input1, weights, numTokens1, kvCache);
        assertEquals(numTokens1, kvCache.getCurrentPos());

        // Second call with 1 token
        int numTokens2 = 1;
        float[] input2 = new float[numTokens2 * config.hiddenSize];
        for (int i = 0; i < input2.length; i++) {
            input2[i] = 0.2f * (i % 3);
        }

        float[] output2 = attentionBlock.forward(input2, weights, numTokens2, kvCache);
        assertEquals(numTokens1 + numTokens2, kvCache.getCurrentPos());
        
        assertNotNull(output1);
        assertNotNull(output2);
        assertEquals(numTokens1 * config.hiddenSize, output1.length);
        assertEquals(numTokens2 * config.hiddenSize, output2.length);
    }

    @Test
    public void testInputTokenCountMismatch() {
        int declaredTokens = 2;
        int actualTokens = 3;
        float[] input = new float[actualTokens * config.hiddenSize];
        
        IllegalArgumentException exception = assertThrows(
            IllegalArgumentException.class,
            () -> attentionBlock.forward(input, weights, declaredTokens, kvCache)
        );
        
        assertTrue(exception.getMessage().contains("Token count mismatch"));
    }

    @Test
    public void testOutputDimensionality() {
        int[] tokenCounts = {1, 2, 4, 8};
        
        for (int numTokens : tokenCounts) {
            kvCache.reset();
            float[] input = new float[numTokens * config.hiddenSize];
            
            for (int i = 0; i < input.length; i++) {
                input[i] = 0.05f * (i % 13);
            }
            
            float[] output = attentionBlock.forward(input, weights, numTokens, kvCache);
            
            assertEquals(numTokens * config.hiddenSize, output.length,
                "Output dimension mismatch for " + numTokens + " tokens");
        }
    }

    @Test
    public void testKVCacheUpdates() {
        int numTokens = 2;
        float[] input = new float[numTokens * config.hiddenSize];
        
        for (int i = 0; i < input.length; i++) {
            input[i] = 0.1f * i;
        }

        int initialPos = kvCache.getCurrentPos();
        attentionBlock.forward(input, weights, numTokens, kvCache);
        
        assertEquals(initialPos + numTokens, kvCache.getCurrentPos());
        
        // Verify cache contains data
        for (int pos = 0; pos < numTokens; pos++) {
            float[] key = kvCache.getKeyAt(pos);
            float[] value = kvCache.getValueAt(pos);
            
            assertNotNull(key);
            assertNotNull(value);
            assertEquals(config.numKeyValueHeads * config.headDim, key.length);
            assertEquals(config.numKeyValueHeads * config.headDim, value.length);
        }
    }

    @Test
    public void testResidualConnection() {
        int numTokens = 1;
        float[] input = new float[numTokens * config.hiddenSize];
        
        // Set specific input values
        for (int i = 0; i < input.length; i++) {
            input[i] = 1.0f;
        }

        float[] output = attentionBlock.forward(input, weights, numTokens, kvCache);
        
        // Output should include residual connection (input + attention_output + bias)
        // Since we set input to 1.0 and bias to 0.1, output should be influenced by both
        for (int i = 0; i < output.length; i++) {
            assertTrue(Math.abs(output[i]) > 0.5f, 
                "Output should reflect residual connection at index " + i);
        }
    }

    @Test
    public void testDifferentLayerIndices() {
        // Test even layer (should have sliding window)
        AttentionBlock evenLayer = new AttentionBlock(config, 0);
        
        // Test odd layer (should not have sliding window)
        AttentionBlock oddLayer = new AttentionBlock(config, 1);
        
        int numTokens = 1;
        float[] input = new float[numTokens * config.hiddenSize];
        for (int i = 0; i < input.length; i++) {
            input[i] = 0.1f * i;
        }

        KVCache kvCache1 = new KVCache(128, config.numKeyValueHeads, config.headDim);
        KVCache kvCache2 = new KVCache(128, config.numKeyValueHeads, config.headDim);

        float[] output1 = evenLayer.forward(input, weights, numTokens, kvCache1);
        float[] output2 = oddLayer.forward(input, weights, numTokens, kvCache2);
        
        assertNotNull(output1);
        assertNotNull(output2);
        assertEquals(output1.length, output2.length);
    }

    @Test
    public void testNumericalStability() {
        int numTokens = 1;
        float[] input = new float[numTokens * config.hiddenSize];
        
        // Test with very small values
        for (int i = 0; i < input.length; i++) {
            input[i] = 1e-6f;
        }

        float[] output = attentionBlock.forward(input, weights, numTokens, kvCache);
        
        // Check for NaN or infinite values
        for (float val : output) {
            assertFalse(Float.isNaN(val), "Output contains NaN");
            assertFalse(Float.isInfinite(val), "Output contains infinite value");
        }
    }

    @Test
    public void testZeroInput() {
        int numTokens = 2;
        float[] input = new float[numTokens * config.hiddenSize];
        // All zeros by default
        
        float[] output = attentionBlock.forward(input, weights, numTokens, kvCache);
        
        assertNotNull(output);
        assertEquals(numTokens * config.hiddenSize, output.length);
        
        // With zero input, output should still be valid (due to bias terms)
        for (float val : output) {
            assertFalse(Float.isNaN(val));
            assertFalse(Float.isInfinite(val));
        }
    }
}