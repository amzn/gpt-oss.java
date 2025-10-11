import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

public class RotaryEmbeddingTest {
    
    @Test
    public void testBasicRotaryEmbedding() {
        RotaryEmbedding rope = new RotaryEmbedding(4, 10000.0f, 2048, 1.0f, 1.0f, 32.0f);
        
        // Simple test with 4-dim head, single token
        float[] query = {1.0f, 2.0f, 3.0f, 4.0f};
        float[] key = {5.0f, 6.0f, 7.0f, 8.0f};
        
        float[][] result = rope.forward(query, key, 1, 0);
        
        assertNotNull(result);
        assertEquals(2, result.length);
        assertEquals(4, result[0].length);
        assertEquals(4, result[1].length);
        
        // At position 0, rotation should still occur due to cos/sin calculations
        // Even if position is 0, cos(0) = 1 and sin(0) = 0, but the rotation formula still applies
        System.out.println("Query: [" + query[0] + ", " + query[1] + ", " + query[2] + ", " + query[3] + "]");
        System.out.println("Result: [" + result[0][0] + ", " + result[0][1] + ", " + result[0][2] + ", " + result[0][3] + "]");
        
        // Test with non-zero position to ensure rotation happens
        float[][] result2 = rope.forward(query, key, 1, 1);
        
        // At position 1, we should definitely see different values
        assertFalse(java.util.Arrays.equals(result[0], result2[0]));
    }
    
    @Test
    public void testMultiTokenRotaryEmbedding() {
        RotaryEmbedding rope = new RotaryEmbedding(4, 10000.0f, 2048, 1.0f, 1.0f, 32.0f);
        
        // 2 tokens, 4-dim head
        float[] query = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
        float[] key = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
        
        float[][] result = rope.forward(query, key, 2, 0);
        
        assertEquals(8, result[0].length);
        assertEquals(8, result[1].length);
    }
    
    @Test
    public void testWithPositionOffset() {
        RotaryEmbedding rope = new RotaryEmbedding(4, 10000.0f, 2048, 1.0f, 1.0f, 32.0f);
        
        float[] query = {1.0f, 2.0f, 3.0f, 4.0f};
        float[] key = {1.0f, 2.0f, 3.0f, 4.0f};
        
        float[][] result1 = rope.forward(query, key, 1, 0);
        float[][] result2 = rope.forward(query, key, 1, 5);
        
        // Different positions should produce different results
        assertFalse(java.util.Arrays.equals(result1[0], result2[0]));
        assertFalse(java.util.Arrays.equals(result1[1], result2[1]));
    }
    
    @Test
    public void testScalingFactor() {
        RotaryEmbedding rope1 = new RotaryEmbedding(4, 10000.0f, 2048, 1.0f, 1.0f, 32.0f);
        RotaryEmbedding rope2 = new RotaryEmbedding(4, 10000.0f, 2048, 2.0f, 1.0f, 32.0f);
        
        float[] query = {1.0f, 2.0f, 3.0f, 4.0f};
        float[] key = {1.0f, 2.0f, 3.0f, 4.0f};
        
        float[][] result1 = rope1.forward(query, key, 1, 1);
        float[][] result2 = rope2.forward(query, key, 1, 1);
        
        // Different scaling factors should produce different results
        assertFalse(java.util.Arrays.equals(result1[0], result2[0]));
        assertFalse(java.util.Arrays.equals(result1[1], result2[1]));
    }
}