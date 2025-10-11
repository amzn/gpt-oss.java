/**
 * The parameters are copied from gpt-oss 20B config.json
 * <pre>
 * {
 * "num_hidden_layers":24,
 * "num_experts":32,
 * "experts_per_token":4,
 * "vocab_size":201088,
 * "hidden_size":2880,
 * "intermediate_size":2880,
 * "swiglu_limit":7.0,
 * "head_dim":64,
 * "num_attention_heads":64,
 * "num_key_value_heads":8,
 * "sliding_window":128,
 * "initial_context_length":4096,
 * "rope_theta":150000,
 * "rope_scaling_factor":32.0,
 * "rope_ntk_alpha":1,
 * "rope_ntk_beta":32
 * }
 * </pre>
 */
public class GPTConfig {

    public int numHiddenLayers = 24;
    public int numExperts = 32;
    public int expertsPerToken = 4;
    public int vocabSize = 201088;
    public int hiddenSize = 2880;
    public int intermediateSize = 2880;
    public float swigluLimit = 7.0f;
    public int headDim = 64;
    public int numAttentionHeads = 64;
    public int numKeyValueHeads = 8;
    public int slidingWindow = 128;
    public int initialContextLength = 4096;
    public float ropeTheta = 150000.0f;
    public float ropeScalingFactor = 32.0f;
    public int ropeNtkAlpha = 1;
    public int ropeNtkBeta = 32;

    public GPTConfig(String modelSize) {
        if ("120B".equalsIgnoreCase(modelSize)) {
            System.out.println("Use gpt-oss-120b");
            this.numHiddenLayers = 36;
            this.numExperts = 128;
        }
    }

    @Override
    public String toString() {
        return "gpt-oss-config{" +
                "numHiddenLayers=" + numHiddenLayers +
                ", numExperts=" + numExperts +
                ", expertsPerToken=" + expertsPerToken +
                ", vocabSize=" + vocabSize +
                ", hiddenSize=" + hiddenSize +
                ", intermediateSize=" + intermediateSize +
                ", swigluLimit=" + swigluLimit +
                ", headDim=" + headDim +
                ", numAttentionHeads=" + numAttentionHeads +
                ", numKeyValueHeads=" + numKeyValueHeads +
                ", slidingWindow=" + slidingWindow +
                ", initialContextLength=" + initialContextLength +
                ", ropeTheta=" + ropeTheta +
                ", ropeScalingFactor=" + ropeScalingFactor +
                ", ropeNtkAlpha=" + ropeNtkAlpha +
                ", ropeNtkBeta=" + ropeNtkBeta +
                '}';
    }
}
