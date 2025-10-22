import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;

/**
 * Test utility for validating ModelBinLoader functionality.
 * Prints tensor values from loaded GPT-OSS model weights for debugging.
 */
public class ModelBinLoaderMainTest {

    public static void main(String[] args) {
        System.out.println("=== GPT-OSS Model Weight Inspector ===");
        System.out.println("This tool loads and displays tensor values from GPT-OSS model.bin files");
        System.out.println("Usage: java ModelBinLoader <path/to/model.bin> <layer> <start_index> <count>");
        System.out.println();

        String modelBinPath = args.length > 0 ? args[0] : "/Users/zhangxuv/temp/inference/gpt-oss-20b/model.bin";
        int layer = args.length > 1 ? Integer.parseInt(args[1]) : 0;
        int startIndex = args.length > 2 ? Integer.parseInt(args[2]) : 0;
        int count = args.length > 3 ? Integer.parseInt(args[3]) : 6000;

        System.out.println("Loading model weights from: " + modelBinPath);
        System.out.println("Inspecting layer: " + layer + ", starting at index: " + startIndex + ", count: " + count);
        System.out.println();

        TransformerWeights weights = ModelBinLoader.loadModelBin(modelBinPath, new GPTConfig("20B"));
        System.out.println("Model loaded successfully!");
        System.out.println();
        
        // Print global tensors
        System.out.println("--- Global Tensors ---");
        printTensorValues(weights, "embedding.weight", startIndex, count);
        printTensorValues(weights, "unembedding.weight", startIndex, count);
        printTensorValues(weights, "norm.scale", startIndex, count);
        System.out.println();
        
        // Print layer-specific tensors
        System.out.println("--- Layer " + layer + " Tensors ---");
        System.out.println("Attention weights:");
        printTensorValues(weights, "block." + layer + ".attn.norm.scale", startIndex, count);
        printTensorValues(weights, "block." + layer + ".attn.qkv.weight", startIndex, count);
        printTensorValues(weights, "block." + layer + ".attn.qkv.bias", startIndex, count);
        printTensorValues(weights, "block." + layer + ".attn.sinks", startIndex, count);
        printTensorValues(weights, "block." + layer + ".attn.out.weight", startIndex, count);
        printTensorValues(weights, "block." + layer + ".attn.out.bias", startIndex, count);
        System.out.println("\nMLP weights:");
        printTensorValues(weights, "block." + layer + ".mlp.norm.scale", startIndex, count);
        printTensorValues(weights, "block." + layer + ".mlp.gate.weight", startIndex, count);
        printTensorValues(weights, "block." + layer + ".mlp.gate.bias", startIndex, count);
        printTensorValues(weights, "block." + layer + ".mlp.mlp1_weight.blocks", startIndex, count);
        printTensorValues(weights, "block." + layer + ".mlp.mlp1_bias", startIndex, count);
        printTensorValues(weights, "block." + layer + ".mlp.mlp2_weight.blocks", startIndex, count);
        printTensorValues(weights, "block." + layer + ".mlp.mlp2_bias", startIndex, count);
        
        System.out.println();
        System.out.println("Weight inspection completed!");
    }

    /** Routes tensor printing based on tensor name pattern */
    private static void printTensorValues(TransformerWeights weights, String tensorName, int startIndex, int count) {
        System.out.println(tensorName);

        switch (tensorName) {
            case "embedding.weight" -> printFloatArray(weights.embeddingWeight, startIndex, count);
            case "unembedding.weight" -> printFloatArray(weights.unembeddingWeight, startIndex, count);
            case "norm.scale" -> printFloatArray(weights.normScale, startIndex, count);
            default -> {
                if (tensorName.matches("block\\.\\d+\\..*")) {
                    int layer = extractLayerNumber(tensorName);
                    printLayerTensor(weights, tensorName, layer, startIndex, count);
                } else {
                    System.err.println("Unknown tensor: " + tensorName);
                }
            }
        }
    }

    /** Prints layer-specific tensor values */
    private static void printLayerTensor(TransformerWeights weights, String tensorName, int layer, int startIndex, int count) {
        String suffix = tensorName.substring(tensorName.indexOf('.', tensorName.indexOf('.') + 1) + 1);

        switch (suffix) {
            case "attn.norm.scale" -> printFloatArray(weights.attnNormScale[layer], startIndex, count);
            case "attn.qkv.weight" -> printFloatArray(weights.qkv[layer], startIndex, count);
            case "attn.qkv.bias" -> printFloatArray(weights.qkvBias[layer], startIndex, count);
            case "attn.sinks" -> printFloatArray(weights.attnSinks[layer], startIndex, count);
            case "attn.out.weight" -> printFloatArray(weights.wo[layer], startIndex, count);
            case "attn.out.bias" -> printFloatArray(weights.oBias[layer], startIndex, count);
            case "mlp.norm.scale" -> printFloatArray(weights.mlpNormScale[layer], startIndex, count);
            case "mlp.gate.weight" -> printFloatArray(weights.mlpGateWeight[layer], startIndex, count);
            case "mlp.gate.bias" -> printFloatArray(weights.mlpGateBias[layer], startIndex, count);
            case "mlp.mlp1_weight.blocks" -> printMemorySegmentFP16(weights.mlp1Weight[layer], startIndex, count);
            case "mlp.mlp1_bias" -> printFloatArray(weights.mlp1Bias[layer], startIndex, count);
            case "mlp.mlp2_weight.blocks" -> printMemorySegmentFP16(weights.mlp2Weight[layer], startIndex, count);
            case "mlp.mlp2_bias" -> printFloatArray(weights.mlp2Bias[layer], startIndex, count);
            default -> System.err.println("Unknown layer tensor: " + suffix);
        }
    }

    /** Extracts layer number from tensor name pattern */
    private static int extractLayerNumber(String tensorName) {
        int start = tensorName.indexOf('.') + 1;
        int end = tensorName.indexOf('.', start);
        return Integer.parseInt(tensorName.substring(start, end));
    }

    /** Prints float array values with range bounds */
    private static void printFloatArray(float[] array, int startIndex, int count) {
        if (array == null) {
            System.out.println("null");
            return;
        }

        int actualStart = Math.max(0, startIndex);
        int actualEnd = Math.min(array.length, actualStart + count);

        // Print entire array if small
        if (array.length <= 128) {
            actualStart = 0;
            actualEnd = array.length;
        }

        for (int i = actualStart; i < actualEnd; i++) {
            System.out.print(String.format("%.4f,", array[i]));
        }
        System.out.println();
    }

    /** Prints BF16 MemorySegment values converted to float */
    private static void printMemorySegmentBF16(MemorySegment segment, int startIndex, int count) {
        if (segment == null) {
            System.out.println("null");
            return;
        }

        long totalElements = segment.byteSize() / 2;
        int actualStart = Math.max(0, startIndex);
        int actualEnd = Math.min((int)totalElements, actualStart + count);

        for (int i = actualStart; i < actualEnd; i++) {
            short bf16 = segment.get(ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.BIG_ENDIAN), i * 2L);
            float value = bfloat16ToFloat(bf16);
            System.out.print(String.format("%.4f,", value));
        }
        System.out.println();
    }

    /** Prints FP16 MemorySegment values converted to float */
    private static void printMemorySegmentFP16(MemorySegment segment, int startIndex, int count) {
        if (segment == null) {
            System.out.println("null");
            return;
        }

        long totalElements = segment.byteSize() / 4;
        int actualStart = Math.max(0, startIndex);
        int actualEnd = Math.min((int)totalElements, actualStart + count);

        for (int i = actualStart; i < actualEnd; i++) {
            short value = segment.get(ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN), i * 2L);
            float v = bfloat16ToFloat(value);
            System.out.print(String.format("%.4f,", v));
        }
        System.out.println();
    }

    /** Converts BF16 to float by shifting bits */
    private static float bfloat16ToFloat(short bf16) {
        int intBits = (bf16 & 0xFFFF) << 16;
        return Float.intBitsToFloat(intBits);
    }
}