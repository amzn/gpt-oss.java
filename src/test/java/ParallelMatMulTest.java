import org.junit.jupiter.api.Test;
import java.util.Random;
import static org.junit.jupiter.api.Assertions.*;

class ParallelMatMulTest {
    
    private static float[] simpleMatmul(float[] x, float[] w, int n, int d) {
        float[] result = new float[d];
        for (int i = 0; i < d; i++) {
            float val = 0.0f;
            for (int j = 0; j < n; j++) {
                val += w[i * n + j] * x[j];
            }
            result[i] = val;
        }
        return result;
    }
    
    @Test
    void testSmallMatrix() {
        float[] x = {1.0f, 2.0f, 3.0f};
        float[] w = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
        
        float[] expected = simpleMatmul(x, w, 3, 2);
        float[] result = ParallelMatMul.matmul(x, w, 3, 2);
        
        assertArrayEquals(expected, result, 1e-6f);
    }
    
    @Test
    void testSingleElement() {
        float[] x = {5.0f};
        float[] w = {3.0f};
        
        float[] expected = simpleMatmul(x, w, 1, 1);
        float[] result = ParallelMatMul.matmul(x, w, 1, 1);
        
        assertArrayEquals(expected, result, 1e-6f);
    }
    
    @Test
    void testZeroVector() {
        float[] x = {0.0f, 0.0f, 0.0f};
        float[] w = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
        
        float[] expected = simpleMatmul(x, w, 3, 2);
        float[] result = ParallelMatMul.matmul(x, w, 3, 2);
        
        assertArrayEquals(expected, result, 1e-6f);
    }
    
    @Test
    void testRandomLargeMatrix() {
        Random rand = new Random(42);
        int n = 1024;
        int d = 513;
        
        float[] x = new float[n];
        float[] w = new float[d * n];
        
        for (int i = 0; i < n; i++) x[i] = rand.nextFloat() * 2 - 1;
        for (int i = 0; i < d * n; i++) w[i] = rand.nextFloat() * 2 - 1;
        
        float[] expected = simpleMatmul(x, w, n, d);
        float[] result = ParallelMatMul.matmul(x, w, n, d);
        
        assertArrayEquals(expected, result, 1e-3f);
    }
    
    @Test
    void testRandomMediumMatrix() {
        Random rand = new Random();
        int n = 256;
        int d = 128;
        
        float[] x = new float[n];
        float[] w = new float[d * n];
        
        for (int i = 0; i < n; i++) x[i] = rand.nextFloat();
        for (int i = 0; i < d * n; i++) w[i] = rand.nextFloat() * 0.1f;
        
        float[] expected = simpleMatmul(x, w, n, d);
        float[] result = ParallelMatMul.matmul(x, w, n, d);
        
        assertArrayEquals(expected, result, 1e-4f);
    }
    
    @Test
    void testRandomGPTOSSSize() {
        Random rand = new Random(System.currentTimeMillis());
        int hiddenSize = 2880;
        int qkvDim = 5120; // Smaller for faster test
        
        float[] x = new float[hiddenSize];
        float[] w = new float[qkvDim * hiddenSize];
        
        for (int i = 0; i < hiddenSize; i++) x[i] = rand.nextFloat() * 0.02f;
        for (int i = 0; i < qkvDim * hiddenSize; i++) w[i] = rand.nextFloat() * 0.01f;
        
        float[] expected = simpleMatmul(x, w, hiddenSize, qkvDim);
        float[] result = ParallelMatMul.matmul(x, w, hiddenSize, qkvDim);
        
        assertArrayEquals(expected, result, 1e-4f);
    }
    
    @Test
    void testVectorizedAgainstSimple() {
        Random rand = new Random(789);
        int size = 128;
        
        float[] a = new float[size];
        float[] b = new float[size];
        
        for (int i = 0; i < size; i++) {
            a[i] = rand.nextFloat() * 10 - 5;
            b[i] = rand.nextFloat() * 10 - 5;
        }
        
        float expected = 0.0f;
        for (int i = 0; i < size; i++) {
            expected += a[i] * b[i];
        }

        float result = ParallelMatMul.vectorizedMatmul(a, b, 0, size);

        assertEquals(expected, result, 1e-4f);
    }
    
    @Test
    void testMatmulBF16ExpertVec() {
        int rows = 2;
        int cols = 3;
        
        // Simple test: input vector [1, 2, 3]
        float[] xVec = {1.0f, 2.0f, 3.0f};
        
        // Expert weights: [[1, 2, 3], [4, 5, 6]]
        // Expected result: [1*1+2*2+3*3, 1*4+2*5+3*6] = [14, 32]
        byte[] weightData = new byte[rows * cols * 2]; // 2 bytes per BF16
        
        float[][] weights = {{1.0f, 2.0f, 3.0f}, {4.0f, 5.0f, 6.0f}};
        int offset = 0;
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                short bf16 = floatToBF16(weights[r][c]);
                // Store as little-endian (low byte first)
                weightData[offset++] = (byte) (bf16 & 0xFF);
                weightData[offset++] = (byte) ((bf16 >> 8) & 0xFF);
            }
        }
        
        java.lang.foreign.MemorySegment memSeg = java.lang.foreign.MemorySegment.ofArray(weightData);
        
        float[] result = ParallelMatMul.matmulBF16ExpertVec(xVec, memSeg, 0, rows, cols);
        float[] expected = {14.0f, 32.0f};
        
        assertArrayEquals(expected, result, 1e-1f); // BF16 has lower precision
    }
    
    @Test
    void testMatmulBF16ExpertVecSingleElement() {
        int rows = 1;
        int cols = 1;
        
        float[] xVec = {5.0f};
        
        // Single weight: 2.0
        byte[] weightData = new byte[2];
        short bf16 = floatToBF16(2.0f);
        weightData[0] = (byte) (bf16 & 0xFF);
        weightData[1] = (byte) ((bf16 >> 8) & 0xFF);
        
        java.lang.foreign.MemorySegment weights = java.lang.foreign.MemorySegment.ofArray(weightData);
        
        float[] result = ParallelMatMul.matmulBF16ExpertVec(xVec, weights, 0, rows, cols);
        float[] expected = {10.0f}; // 5.0 * 2.0
        
        assertArrayEquals(expected, result, 1e-1f);
    }
    
    @Test
    void testMatmulBF16ExpertVecInvalidDimensions() {
        float[] xVec = {1.0f, 2.0f};
        byte[] weightData = new byte[6]; // 3 elements * 2 bytes
        java.lang.foreign.MemorySegment weights = java.lang.foreign.MemorySegment.ofArray(weightData);
        
        // Should throw when xVec length != cols
        assertThrows(ArrayIndexOutOfBoundsException.class, () -> {
            ParallelMatMul.matmulBF16ExpertVec(xVec, weights, 0, 1, 3);
        });
    }
    
    @Test
    void testMatmulBF16ExpertVecLargeDimensions() {
        Random rand = new Random(42);
        int rows = 5760; // GPT-OSS MLP intermediate size
        int cols = 2880; // GPT-OSS hidden size
        
        // Create random input vector
        float[] xVec = new float[cols];
        for (int i = 0; i < cols; i++) {
            xVec[i] = rand.nextFloat() * 0.1f - 0.05f;
        }
        
        // Create BF16 weight data
        byte[] weightData = new byte[rows * cols * 2];
        float[][] weights = new float[rows][cols];
        
        int offset = 0;
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                weights[r][c] = rand.nextFloat() * 0.02f - 0.01f;
                short bf16 = floatToBF16(weights[r][c]);
                weightData[offset++] = (byte) (bf16 & 0xFF);
                weightData[offset++] = (byte) ((bf16 >> 8) & 0xFF);
            }
        }
        
        java.lang.foreign.MemorySegment memSeg = java.lang.foreign.MemorySegment.ofArray(weightData);
        
        // Compute expected result using simple matmul
        float[] expected = new float[rows];
        for (int r = 0; r < rows; r++) {
            float acc = 0.0f;
            for (int c = 0; c < cols; c++) {
                acc += weights[r][c] * xVec[c];
            }
            expected[r] = acc;
        }
        
        float[] result = ParallelMatMul.matmulBF16ExpertVec(xVec, memSeg, 0, rows, cols);
        
        assertArrayEquals(expected, result, 1e-2f); // BF16 precision tolerance
    }
    
    // Helper method to convert float to BF16
    private static short floatToBF16(float f) {
        int bits = Float.floatToIntBits(f);
        return (short) ((bits >>> 16) & 0xFFFF);
    }
}