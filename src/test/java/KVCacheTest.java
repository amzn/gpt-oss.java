import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

public class KVCacheTest {

    @Test
    public void testInitialization() {
        KVCache cache = new KVCache(10, 4, 8);
        assertEquals(0, cache.getCurrentPos());
    }

    @Test
    public void testUpdate() {
        KVCache cache = new KVCache(10, 2, 4);
        float[] key = {1, 2, 3, 4, 5, 6, 7, 8};
        float[] value = {9, 10, 11, 12, 13, 14, 15, 16};
        
        cache.update(key, value, 1);
        assertEquals(1, cache.getCurrentPos());
        assertArrayEquals(new float[]{1, 2, 3, 4, 5, 6, 7, 8}, cache.getKeyAt(0));
        assertArrayEquals(new float[]{9, 10, 11, 12, 13, 14, 15, 16}, cache.getValueAt(0));
    }

    @Test
    public void testMultipleUpdates() {
        KVCache cache = new KVCache(10, 2, 2);
        float[] key1 = {1, 2, 3, 4};
        float[] value1 = {5, 6, 7, 8};
        float[] key2 = {9, 10, 11, 12};
        float[] value2 = {13, 14, 15, 16};
        
        cache.update(key1, value1, 1);
        cache.update(key2, value2, 1);
        
        assertEquals(2, cache.getCurrentPos());
        assertArrayEquals(new float[]{1, 2, 3, 4}, cache.getKeyAt(0));
        assertArrayEquals(new float[]{9, 10, 11, 12}, cache.getKeyAt(1));
    }

    @Test
    public void testReset() {
        KVCache cache = new KVCache(10, 2, 2);
        float[] key = {1, 2, 3, 4};
        float[] value = {5, 6, 7, 8};
        
        cache.update(key, value, 1);
        assertEquals(1, cache.getCurrentPos());
        
        cache.reset();
        assertEquals(0, cache.getCurrentPos());
    }

    @Test
    public void testBatchUpdateAndSequentialAccess() {
        KVCache cache = new KVCache(100, 8, 64);
        int batchSize = 5;
        int vectorSize = 8 * 64; // numHeads * headDim
        
        // Create batch data
        float[] keys = new float[batchSize * vectorSize];
        float[] values = new float[batchSize * vectorSize];
        for (int i = 0; i < keys.length; i++) {
            keys[i] = i + 1.0f;
            values[i] = i + 1000.0f;
        }
        
        // Update cache with batch
        cache.update(keys, values, batchSize);
        assertEquals(batchSize, cache.getCurrentPos());
        
        // Verify each position
        for (int pos = 0; pos < batchSize; pos++) {
            float[] expectedKey = new float[vectorSize];
            float[] expectedValue = new float[vectorSize];
            System.arraycopy(keys, pos * vectorSize, expectedKey, 0, vectorSize);
            System.arraycopy(values, pos * vectorSize, expectedValue, 0, vectorSize);
            
            assertArrayEquals(expectedKey, cache.getKeyAt(pos));
            assertArrayEquals(expectedValue, cache.getValueAt(pos));
        }
        
        // Add more tokens and verify incremental position
        float[] moreKeys = new float[2 * vectorSize];
        float[] moreValues = new float[2 * vectorSize];
        for (int i = 0; i < moreKeys.length; i++) {
            moreKeys[i] = i + 2000.0f;
            moreValues[i] = i + 3000.0f;
        }
        
        cache.update(moreKeys, moreValues, 2);
        assertEquals(7, cache.getCurrentPos());
        
        // Verify the new tokens were added correctly
        assertArrayEquals(java.util.Arrays.copyOfRange(moreKeys, 0, vectorSize), cache.getKeyAt(5));
        assertArrayEquals(java.util.Arrays.copyOfRange(moreValues, vectorSize, 2 * vectorSize), cache.getValueAt(6));
    }
}