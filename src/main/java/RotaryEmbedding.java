public class RotaryEmbedding {

    private final int headDim;
    private final float base;
    private final int initialContextLength;
    private final float scalingFactor;
    private final float ntkAlpha;
    private final float ntkBeta;
    
    // Cached precomputed values
    private final float[] cachedInvFreq;
    private final float cachedConcentration;
    
    public RotaryEmbedding(int headDim, float base, int initialContextLength, 
                          float scalingFactor, float ntkAlpha, float ntkBeta) {
        this.headDim = headDim;
        this.base = base;
        this.initialContextLength = initialContextLength;
        this.scalingFactor = scalingFactor;
        this.ntkAlpha = ntkAlpha;
        this.ntkBeta = ntkBeta;
        
        // Precompute once during initialization
        this.cachedInvFreq = computeInvFreq();
        this.cachedConcentration = computeConcentration();
    }
    
    private float[] computeInvFreq() {
        float[] freq = new float[headDim / 2];
        for (int i = 0; i < headDim / 2; i++) {
            freq[i] = (float) Math.pow(base, (2.0f * i) / headDim);
        }
        
        float[] invFreq = new float[headDim / 2];
        
        if (scalingFactor > 1.0f) {
            float dHalf = headDim / 2.0f;
            float low = (float) (dHalf * Math.log(initialContextLength / (ntkBeta * 2 * Math.PI)) / Math.log(base));
            float high = (float) (dHalf * Math.log(initialContextLength / (ntkAlpha * 2 * Math.PI)) / Math.log(base));
            
            for (int i = 0; i < headDim / 2; i++) {
                float interpolation = 1.0f / (scalingFactor * freq[i]);
                float extrapolation = 1.0f / freq[i];
                
                float ramp = (i - low) / (high - low);
                float mask = 1.0f - Math.max(0.0f, Math.min(1.0f, ramp));
                
                invFreq[i] = interpolation * (1 - mask) + extrapolation * mask;
            }
        } else {
            for (int i = 0; i < headDim / 2; i++) {
                invFreq[i] = 1.0f / freq[i];
            }
        }
        
        return invFreq;
    }
    
    private float computeConcentration() {
        if (scalingFactor > 1.0f) {
            return (float) (0.1 * Math.log(scalingFactor) + 1.0);
        }
        return 1.0f;
    }
    
    private float[][] computeCosSin(int numTokens, int positionOffset) {
        float[][] cosSin = new float[2][numTokens * headDim / 2];
        
        for (int t = 0; t < numTokens; t++) {
            for (int i = 0; i < headDim / 2; i++) {
                float freqs = (positionOffset + t) * cachedInvFreq[i];
                int idx = t * headDim / 2 + i;
                cosSin[0][idx] = (float) Math.cos(freqs) * cachedConcentration;
                cosSin[1][idx] = (float) Math.sin(freqs) * cachedConcentration;
            }
        }
        
        return cosSin;
    }
    
    private float[] applyRotaryEmb(float[] x, float[] cos, float[] sin, int numTokens) {
        float[] result = new float[x.length];
        int numHeads = x.length / (numTokens * headDim);
        
        for (int t = 0; t < numTokens; t++) {
            for (int h = 0; h < numHeads; h++) {
                for (int i = 0; i < headDim / 2; i++) {
                    int idx1 = t * numHeads * headDim + h * headDim + i;
                    int idx2 = t * numHeads * headDim + h * headDim + i + headDim / 2;
                    int cosIdx = t * headDim / 2 + i;
                    
                    float x1 = x[idx1];
                    float x2 = x[idx2];
                    float c = cos[cosIdx];
                    float s = sin[cosIdx];
                    
                    result[idx1] = x1 * c - x2 * s;
                    result[idx2] = x2 * c + x1 * s;
                }
            }
        }
        
        return result;
    }
    
    public float[][] forward(float[] query, float[] key, int numTokens, int positionOffset) {
        float[][] cosSin = computeCosSin(numTokens, positionOffset);
        float[] cos = cosSin[0];
        float[] sin = cosSin[1];
        
        float[] rotatedQuery = applyRotaryEmb(query, cos, sin, numTokens);
        float[] rotatedKey = applyRotaryEmb(key, cos, sin, numTokens);
        
        return new float[][]{rotatedQuery, rotatedKey};
    }
}