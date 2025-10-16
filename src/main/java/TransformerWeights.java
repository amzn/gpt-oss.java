import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;

public class TransformerWeights {

    // Token embeddings
    // embedding.weight: [vocab_size, hidden_size] = [201088, 2880]
    float[] embeddingWeight;
    // unembedding.weight: [vocab_size, hidden_size] = [201088, 2880]
    float[] unembeddingWeight;

    // norm.scale for final layer: [hidden_size] = [2880]
    float[] normScale;

    // ---------------- Attention Block ----------------

    // block.N.attn.norm.scale: [hidden_size] = [2880]
    float[][] attnNormScale;
    // block.N.attn.qkv.weight - [5120, 2880]
    float[][] qkv;
    // block.N.attn.qkv.bias - [5120]
    float[][] qkvBias;
    // block.N.attn.sinks: [num_attention_heads] = [64]
    float[][] attnSinks;
    // block.N.attn.out.weight: [hidden_size, num_attention_heads * head_dim] = [2880, 4096]
    float[][] wo;
    // block.N.attn.out.bias: [hidden_size] = [2880]
    float[][] oBias;

    // ---------------- MLP ----------------

    // block.N.mlp.norm.scale: [mlp_intermediate_size] = [2880]
    float[][] mlpNormScale;
    // block.N.mlp.gate.weight: [numExperts, hidden_size] = [32, 2880]
    float[][] mlpGateWeight;
    // block.N.mlp.gate.bias: [numExperts] = [32]
    float[][] mlpGateBias;

    // Dequantization block.N.mlp.mlp1_weight.blocks: [32, 5760, 90, 16]
    // mmap files that contains the BF16 weights that were converted out of quantized MXFP4
    MemorySegment[] mlp1Weight;
    // block.N.mlp.mlp1_bias: [numExperts, intermediate_size * 2] = [32, 5760]
    float[][] mlp1Bias;
    // block.N.mlp.mlp2_weight.blocks: [32, 2880, 90, 16]
    // mmap files that contains the BF16 weights that were converted out of quantized MXFP4
    MemorySegment[] mlp2Weight;
    // block.N.mlp.mlp2_bias: [numExperts, hidden_size] = [32, 2880]
    float[][] mlp2Bias;

    float[][] mlp1Scales;
    float[][] mlp2Scales;

    // mapped weights file
    Arena arena;
}
