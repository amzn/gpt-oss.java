public class KVCache {

    private final float[][] keyCache;
    private final float[][] valueCache;
    private final int maxSeqLen;
    private final int numHeads;
    private final int headDim;
    private int currentPos;

    public KVCache(int maxSeqLen, int numHeads, int headDim) {
        this.maxSeqLen = maxSeqLen;
        this.numHeads = numHeads;
        this.headDim = headDim;
        this.keyCache = new float[maxSeqLen][numHeads * headDim];
        this.valueCache = new float[maxSeqLen][numHeads * headDim];
        this.currentPos = 0;
    }

    /**
     * Store new key and value vectors for the current sequence positions.
     *
     * @param key    Key vectors to cache [seqLen * numHeads * headDim]
     * @param value  Value vectors to cache [seqLen * numHeads * headDim]
     * @param seqLen Number of new tokens being processed
     */
    public void update(float[] key, float[] value, int seqLen) {
        for (int i = 0; i < seqLen; i++) {
            System.arraycopy(key, i * numHeads * headDim,
                    keyCache[currentPos + i], 0, numHeads * headDim);
            System.arraycopy(value, i * numHeads * headDim,
                    valueCache[currentPos + i], 0, numHeads * headDim);
        }
        currentPos += seqLen;
    }

    /**
     * Get direct access to key at specific position for in-place reading.
     *
     * @param pos Position in sequence
     * @return Direct reference to key vector at position
     */
    public float[] getKeyAt(int pos) {
        return keyCache[pos];
    }

    /**
     * Get direct access to value at specific position for in-place reading.
     *
     * @param pos Position in sequence
     * @return Direct reference to value vector at position
     */
    public float[] getValueAt(int pos) {
        return valueCache[pos];
    }

    public int getCurrentPos() {
        return currentPos;
    }

    public void reset() {
        currentPos = 0;
    }
}