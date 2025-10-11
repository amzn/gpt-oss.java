import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;

public class MatmulBF16ExpertMainTest {

    public static void main(String[] args) throws InterruptedException {
        // Test parameters matching GPT-OSS-20B MLP dimensions
        int numExperts = 32;
        int rows = 5760;
        int cols = 2880;
        int expertIdx = 15; // Test with middle expert
        
        // Create test data
        float[] inputVec = new float[cols];
        for (int i = 0; i < cols; i++) {
            inputVec[i] = (float) Math.random() - 0.5f;
        }
        
        // Create BF16 expert weights in MemorySegment
        MemorySegment expertWeights = createTestBF16Weights(numExperts, rows, cols);
        
        // Warmup
        for (int i = 0; i < 20000; i++) {
            ParallelMatMul.matmulBF16ExpertVec(inputVec, expertWeights, expertIdx, rows, cols);
        }

        Thread.sleep(1000);

        // Benchmark
        int iterations = 5000;
        long start = System.nanoTime();
        float[] result = null;
        for (int i = 0; i < iterations; i++) {
            result = ParallelMatMul.matmulBF16ExpertVec(inputVec, expertWeights, expertIdx, rows, cols);
        }
        long totalTime = System.nanoTime() - start;
        
        double avgTimeMs = totalTime / 1_000_000.0 / iterations;

        System.out.printf("=== matmulBF16ExpertVec Performance Test ===\n");
        System.out.printf("Matrix size: %d x %d (expert %d/%d)\n", rows, cols, expertIdx, numExperts);
        System.out.printf("Input vector size: %d\n", cols);
        System.out.printf("Output vector size: %d\n", rows);
        System.out.printf("Average time: %.3f ms\n", avgTimeMs);
        System.out.printf("Result sample: [%.6f, %.6f, %.6f, ...]\n",
                         result[0], result[1], result[2]);
    }
    
    /**
     * Creates test BF16 weights stored in MemorySegment
     * Layout: [Expert₀][Expert₁]...[Expertₙ] where each expert is [rows×cols] BF16 matrix
     */
    private static MemorySegment createTestBF16Weights(int numExperts, int rows, int cols) {
        long totalSize = (long) numExperts * rows * cols * 2L; // 2 bytes per BF16
        MemorySegment segment = Arena.global().allocate(totalSize);
        
        // Fill with random BF16 values
        for (int expert = 0; expert < numExperts; expert++) {
            long expertOffset = (long) expert * rows * cols * 2L;
            for (int r = 0; r < rows; r++) {
                for (int c = 0; c < cols; c++) {
                    long offset = expertOffset + ((long) r * cols + c) * 2L;
                    float value = (float) (Math.random() - 0.5) * 0.1f; // Small random values
                    short bf16Value = floatToBF16(value);
                    segment.set(ValueLayout.JAVA_SHORT_UNALIGNED, offset, bf16Value);
                }
            }
        }
        
        return segment;
    }
    
    /**
     * Convert float32 to BF16 (Brain Floating Point 16-bit)
     * BF16 format: 1 sign bit + 8 exponent bits + 7 mantissa bits
     */
    private static short floatToBF16(float value) {
        int bits = Float.floatToRawIntBits(value);
        // BF16 is just the upper 16 bits of float32
        return (short) (bits >>> 16);
    }
}