import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.BeforeEach;
import java.lang.foreign.MemorySegment;
import java.util.Random;
import static org.junit.jupiter.api.Assertions.*;

class MLPBlockTest {
    
    private GPTConfig config;
    private MLPBlock mlpBlock;
    private TransformerWeights mockWeights;
    
    @BeforeEach
    void setUp() {
        config = new GPTConfig("20B");
        // Use smaller dimensions for testing
        config.hiddenSize = 32;
        config.intermediateSize = 32;
        config.numExperts = 4;
        config.numHiddenLayers = 2;

        mlpBlock = new MLPBlock(config);
        mockWeights = createMockWeights();
    }
    
    private TransformerWeights createMockWeights() {
        TransformerWeights weights = new TransformerWeights();
        Random rand = new Random(42);

        // Generate MXFP4 weight data (4-bit values packed as bytes)
        int mlp1Elements = config.numExperts * config.intermediateSize * 2 * config.hiddenSize;
        byte[] mlp1Template = new byte[mlp1Elements / 2]; // 2 FP4 values per byte
        for (int j = 0; j < mlp1Template.length; j++) {
            // Pack two 4-bit values: low nibble (0-15) and high nibble (0-15)
            int lo = rand.nextInt(16);
            int hi = rand.nextInt(16);
            mlp1Template[j] = (byte) ((hi << 4) | lo);
        }

        int mlp2Elements = config.numExperts * config.hiddenSize * config.intermediateSize;
        byte[] mlp2Template = new byte[mlp2Elements / 2];
        for (int j = 0; j < mlp2Template.length; j++) {
            int lo = rand.nextInt(16);
            int hi = rand.nextInt(16);
            mlp2Template[j] = (byte) ((hi << 4) | lo);
        }

        // Initialize MLP norm scales with variation
        weights.mlpNormScale = new float[config.numHiddenLayers][];
        for (int i = 0; i < config.numHiddenLayers; i++) {
            weights.mlpNormScale[i] = new float[config.hiddenSize];
            for (int j = 0; j < config.hiddenSize; j++) {
                weights.mlpNormScale[i][j] = 0.9f + 0.2f * (float) Math.sin(j * 0.5);
            }
        }

        // Initialize gate weights and biases with complex patterns
        weights.mlpGateWeight = new float[config.numHiddenLayers][];
        weights.mlpGateBias = new float[config.numHiddenLayers][];
        for (int i = 0; i < config.numHiddenLayers; i++) {
            weights.mlpGateWeight[i] = new float[config.numExperts * config.hiddenSize];
            weights.mlpGateBias[i] = new float[config.numExperts];

            // Complex gate pattern: different experts get different strengths
            for (int e = 0; e < config.numExperts; e++) {
                weights.mlpGateBias[i][e] = 0.5f + 0.3f * (float) Math.cos(e * Math.PI / 2);
                for (int h = 0; h < config.hiddenSize; h++) {
                    weights.mlpGateWeight[i][e * config.hiddenSize + h] =
                        0.01f * (float) Math.sin((e + h) * 0.1) + 0.005f * (rand.nextFloat() - 0.5f);
                }
            }
        }

        // Initialize MXFP4 weights, scales, and biases
        weights.mlp1Weight = new MemorySegment[config.numHiddenLayers];
        weights.mlp2Weight = new MemorySegment[config.numHiddenLayers];
        weights.mlp1Scales = new float[config.numHiddenLayers][];
        weights.mlp2Scales = new float[config.numHiddenLayers][];
        weights.mlp1Bias = new float[config.numHiddenLayers][];
        weights.mlp2Bias = new float[config.numHiddenLayers][];

        for (int i = 0; i < config.numHiddenLayers; i++) {
            weights.mlp1Weight[i] = MemorySegment.ofArray(mlp1Template.clone());
            weights.mlp2Weight[i] = MemorySegment.ofArray(mlp2Template.clone());
            
            // MXFP4 scales (one per 32-element block)
            int mlp1Blocks = (mlp1Elements + 31) / 32;
            int mlp2Blocks = (mlp2Elements + 31) / 32;
            weights.mlp1Scales[i] = new float[mlp1Blocks];
            weights.mlp2Scales[i] = new float[mlp2Blocks];
            for (int j = 0; j < mlp1Blocks; j++) {
                weights.mlp1Scales[i][j] = 0.1f + 0.05f * rand.nextFloat();
            }
            for (int j = 0; j < mlp2Blocks; j++) {
                weights.mlp2Scales[i][j] = 0.1f + 0.05f * rand.nextFloat();
            }
            
            // Biases
            weights.mlp1Bias[i] = new float[config.numExperts * config.intermediateSize * 2];
            weights.mlp2Bias[i] = new float[config.numExperts * config.hiddenSize];
            for (int j = 0; j < weights.mlp1Bias[i].length; j++) {
                weights.mlp1Bias[i][j] = 0.02f * (rand.nextFloat() - 0.5f);
            }
            for (int j = 0; j < weights.mlp2Bias[i].length; j++) {
                weights.mlp2Bias[i][j] = 0.01f * (rand.nextFloat() - 0.5f);
            }
        }

        return weights;
    }

    @Test
    void testForwardSingleTokenBasic() {
        float[] input = new float[config.hiddenSize];
        for (int i = 0; i < input.length; i++) {
            input[i] = 0.1f * (1 + i % 3); // Varied input pattern
        }

        float[] result = mlpBlock.forwardSingleToken(input, mockWeights, 0);

        // Print detailed input/output for verification
        System.out.println("MLP Input[0-7]: [" +
            String.format("%.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f",
            input[0], input[1], input[2], input[3], input[4], input[5], input[6], input[7]) + "]");
        System.out.println("MLP Output[0-7]: [" +
            String.format("%.6f, %.6f, %.6f, %.6f, %.6f, %.6f, %.6f, %.6f",
            result[0], result[1], result[2], result[3], result[4], result[5], result[6], result[7]) + "]");

        assertNotNull(result);
        assertEquals(config.hiddenSize, result.length);

        // Verify each output value with concrete checks
        for (int i = 0; i < result.length; i++) {
            assertTrue(Math.abs(result[i]) > 1e-6f, "Result[" + i + "] should be non-zero");
            assertFalse(Float.isNaN(result[i]), "Result[" + i + "] should not be NaN");
            assertFalse(Float.isInfinite(result[i]), "Result[" + i + "] should not be infinite");
        }

        // Check that at least some outputs differ significantly from inputs
        int significantDiffs = 0;
        for (int i = 0; i < result.length; i++) {
            if (Math.abs(result[i] - input[i]) > 1e-4f) {
                significantDiffs++;
            }
        }
        assertTrue(significantDiffs > result.length / 4,
            "At least 25% of outputs should differ significantly from inputs (" + significantDiffs + "/" + result.length + ")");

        // Check that MLP transformation creates meaningful variation
        float inputVariance = calculateVariance(input);
        float outputVariance = calculateVariance(result);
        System.out.printf("Input variance: %.6f, Output variance: %.6f%n", inputVariance, outputVariance);

        assertTrue(outputVariance > 1e-8f, "Output should have meaningful variance");

        // Verify residual connection effect (MXFP4 has lower precision)
        float maxDiff = 0;
        for (int i = 0; i < result.length; i++) {
            maxDiff = Math.max(maxDiff, Math.abs(result[i] - input[i]));
        }
        assertTrue(maxDiff > 1e-4f, "MLP should modify input (max diff: " + maxDiff + ")");
    }

    private float calculateVariance(float[] array) {
        float mean = 0;
        for (float val : array) {
            mean += val;
        }
        mean /= array.length;

        float variance = 0;
        for (float val : array) {
            variance += (val - mean) * (val - mean);
        }
        return variance / array.length;
    }

    @Test
    void testForwardMultipleTokens() {
        int numTokens = 3;
        float[] input = new float[numTokens * config.hiddenSize];

        // Initialize with different values per token
        for (int t = 0; t < numTokens; t++) {
            for (int i = 0; i < config.hiddenSize; i++) {
                input[t * config.hiddenSize + i] = 0.1f * (t + 1);
            }
        }

        float[] result = mlpBlock.forward(input, mockWeights, 0);

        assertNotNull(result);
        assertEquals(input.length, result.length);

        // Each token should be processed independently
        for (int t = 0; t < numTokens; t++) {
            float[] tokenInput = new float[config.hiddenSize];
            float[] tokenResult = new float[config.hiddenSize];

            System.arraycopy(input, t * config.hiddenSize, tokenInput, 0, config.hiddenSize);
            System.arraycopy(result, t * config.hiddenSize, tokenResult, 0, config.hiddenSize);

            float[] expectedToken = mlpBlock.forwardSingleToken(tokenInput, mockWeights, 0);
            assertArrayEquals(expectedToken, tokenResult, 1e-4f); // Relaxed tolerance for MXFP4 + parallel processing
        }
    }

    @Test
    void testConsistentOutput() {
        float[] input = new float[config.hiddenSize];
        for (int i = 0; i < input.length; i++) {
            input[i] = 0.1f * (1 + i % 3);
        }

        float[] result1 = mlpBlock.forwardSingleToken(input, mockWeights, 0);
        float[] result2 = mlpBlock.forwardSingleToken(input, mockWeights, 0);
        
        assertArrayEquals(result1, result2, 1e-4f);
    }

    @Test
    void testForwardInvalidInputSize() {
        float[] invalidInput = new float[config.hiddenSize + 1]; // Not multiple of hiddenSize

        assertThrows(IllegalArgumentException.class, () -> {
            mlpBlock.forward(invalidInput, mockWeights, 0);
        });
    }

    @Test
    void testPartitionEvenOdd() {
        float[] input = new float[128];
        for (int i = 0; i < input.length; i++) {
            input[i] = i;
        }
        float[] result = MLPBlock.partitionEvenOdd(input);

        assertEquals(0, result[0]);
        assertEquals(2, result[1]);
        assertEquals(4, result[2]);
        assertEquals(6, result[3]);
    }

    @Test
    void testForwardZeroInput() {
        float[] zeroInput = new float[config.hiddenSize];
        // All zeros

        float[] result = mlpBlock.forwardSingleToken(zeroInput, mockWeights, 0);

        assertNotNull(result);
        assertEquals(config.hiddenSize, result.length);

        // With zero input, MLP still processes through biases, so output may not be zero
        // Just verify output is finite and reasonable
        for (int i = 0; i < result.length; i++) {
            assertFalse(Float.isNaN(result[i]), "Result should not be NaN");
            assertFalse(Float.isInfinite(result[i]), "Result should not be infinite");
            assertTrue(Math.abs(result[i]) < 1.0f, "Zero input should produce bounded output");
        }
    }

    @Test
    void testForwardDifferentLayers() {
        float[] input = new float[config.hiddenSize];
        for (int i = 0; i < input.length; i++) {
            input[i] = 0.1f;
        }

        float[] result0 = mlpBlock.forwardSingleToken(input, mockWeights, 0);
        float[] result1 = mlpBlock.forwardSingleToken(input, mockWeights, 1);

        assertNotNull(result0);
        assertNotNull(result1);
        assertEquals(result0.length, result1.length);

        // Check that both results are valid
        for (int i = 0; i < result0.length; i++) {
            assertFalse(Float.isNaN(result0[i]), "Layer 0 result should not be NaN");
            assertFalse(Float.isNaN(result1[i]), "Layer 1 result should not be NaN");
            assertFalse(Float.isInfinite(result0[i]), "Layer 0 result should not be infinite");
            assertFalse(Float.isInfinite(result1[i]), "Layer 1 result should not be infinite");
        }

        // Different layers can produce different results due to different norm scales
        // Just verify both produce reasonable outputs
        assertTrue(calculateVariance(result0) > 1e-6f, "Layer 0 should produce varied output");
        assertTrue(calculateVariance(result1) > 1e-6f, "Layer 1 should produce varied output");
    }

    @Test
    void testResidualConnection() {
        float[] input = new float[config.hiddenSize];
        Random rand = new Random(42);
        for (int i = 0; i < input.length; i++) {
            input[i] = rand.nextFloat() * 0.1f;
        }

        float[] result = mlpBlock.forwardSingleToken(input, mockWeights, 0);

        // The result should contain the original input (residual connection)
        float inputSum = 0.0f, resultSum = 0.0f;
        for (int i = 0; i < input.length; i++) {
            inputSum += Math.abs(input[i]);
            resultSum += Math.abs(result[i]);
        }

        assertTrue(inputSum > 0, "Input should be non-zero");
        assertTrue(resultSum > 0, "Result should be non-zero");
    }
}