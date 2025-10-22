import java.io.IOException;
import java.lang.foreign.ValueLayout;
import java.util.*;
import java.util.stream.Collectors;

import static org.junit.jupiter.api.Assertions.*;

public class ModelSafetensorsLoaderMainTest {

    public static void main(String[] args) throws IOException {
        String modelPath = "/Users/zhangxuv/temp/inference/gpt-oss-20b/original";

        SafetensorsLoader.ModelWeights weights = SafetensorsLoader.loadModel(modelPath);

        assertNotNull(weights);
        assertNotNull(weights.tensors);
        assertFalse(weights.tensors.isEmpty());

        System.out.println("=== Model Parameter Analysis ===");
        System.out.println("Total tensors loaded: " + weights.tensors.size());
        System.out.println();

        // Group and analyze parameters
        analyzeParameterGroups(weights.tensors);
        
        assertTrue(weights.tensors.size() > 0);

        // Check that tensor data is properly loaded
        for (SafetensorsLoader.WeightTensor tensor : weights.tensors.values()) {
            assertNotNull(tensor.name);
            assertNotNull(tensor.dtype);
            assertNotNull(tensor.shape);
            assertNotNull(tensor.data);
            assertTrue(tensor.size > 0);
        }
    }

    private static void analyzeParameterGroups(TreeMap<String, SafetensorsLoader.WeightTensor> tensors) {
        Map<String, Long> groupSizes = new HashMap<>();
        Map<String, Integer> groupCounts = new HashMap<>();
        Map<String, Set<String>> groupDtypes = new HashMap<>();
        Map<String, List<SafetensorsLoader.WeightTensor>> groupSamples = new HashMap<>();
        
        for (SafetensorsLoader.WeightTensor tensor : tensors.values()) {
            String group = categorizeParameter(tensor.name);
            groupSizes.merge(group, tensor.size, Long::sum);
            groupCounts.merge(group, 1, Integer::sum);
            groupDtypes.computeIfAbsent(group, k -> new HashSet<>()).add(tensor.dtype);
            groupSamples.computeIfAbsent(group, t -> new ArrayList<>()).add(tensor);
        }
        
        List<Map.Entry<String, Long>> sortedGroups = groupSizes.entrySet().stream()
            .sorted(Map.Entry.<String, Long>comparingByValue().reversed())
            .collect(Collectors.toList());
            
        System.out.println("Parameter Groups (sorted by size):");
        System.out.println("================================================================");
        
        long totalSize = 0;
        for (Map.Entry<String, Long> entry : sortedGroups) {
            String group = entry.getKey();
            long size = entry.getValue();
            int count = groupCounts.get(group);
            String dtypes = String.join(",", groupDtypes.get(group));
            totalSize += size;
            
            System.out.printf("%-30s %8s (%d, %3d tensors, %s)\n",
                group, formatBytes(size), size, count, dtypes);
            
            // Print first 20 numbers for this tensor type
            SafetensorsLoader.WeightTensor sample = groupSamples.get(group).get(0);
            if (groupSamples.get(group).size() > 1) {
                sample = groupSamples.get(group).get(8);
                printFirst20Numbers(sample, tensors);
                sample = groupSamples.get(group).get(21);
                printFirst20Numbers(sample, tensors);
            } else {
                printFirst20Numbers(sample, tensors);
            }

            System.out.println();
        }
        
        System.out.println("================================================================");
        System.out.printf("%-30s %8s\n", "TOTAL", formatBytes(totalSize));
        System.out.println();
    }
    
    private static String categorizeParameter(String name) {
        if (name.equals("embedding.weight")) return "Token Embeddings";
        if (name.equals("unembedding.weight")) return "Token Unembeddings";
        if (name.equals("norm.scale")) return "Final Layer Norm";
        if (name.contains(".attn.norm.scale")) return "attn- Attention Norms";
        if (name.contains(".attn.qkv.weight")) return "attn- QKV Projections";
        if (name.contains(".attn.qkv.bias")) return "attn- QKV Biases";
        if (name.contains(".attn.sinks")) return "attn- Attention Sinks";
        if (name.contains(".attn.out.weight")) return "attn- Attention Output";
        if (name.contains(".attn.out.bias")) return "attn- Attention Out Bias";
        if (name.contains(".mlp.gate.weight")) return "mlp- MoE Router Weights";
        if (name.contains(".mlp.gate.bias")) return "mlp- MoE Router Bias";
        if (name.contains(".mlp1_weight.blocks")) return "mlp- mlp1_weight blocks";
        if (name.contains(".mlp1_weight.scales")) return "mlp- mlp1_weight scales";
        if (name.contains(".mlp2_weight.blocks")) return "mlp- mlp2_weight blocks";
        if (name.contains(".mlp2_weight.scales")) return "mlp- mlp2_weight scales";
        if (name.contains(".mlp.mlp1_bias")) return "mlp- Expert Up Bias";
        if (name.contains(".mlp.mlp2_bias")) return "mlp- Expert Down Bias";
        if (name.contains(".mlp.norm.scale")) return "mlp- MLP Norms";
        throw new RuntimeException("not recognized type");
    }

    private static void printFirst20Numbers(SafetensorsLoader.WeightTensor tensor, TreeMap<String, SafetensorsLoader.WeightTensor> allTensors) {
        try {
            System.out.print(tensor.name + "  first 256 values: ");
            if ("BF16".equals(tensor.dtype)) {
                int numElements = Math.min(256, (int) (tensor.data.byteSize() / 2));
                for (int i = 0; i < numElements; i++) {
                    short bf16 = tensor.data.get(ValueLayout.JAVA_SHORT, i * 2L);
                    float f32 = bfloat16ToFloat(bf16);
                    System.out.printf("%.4f ", f32);
                }
            } else if ("UE8".equals(tensor.dtype)) {
                int numElements = Math.min(256, (int) tensor.data.byteSize());
                for (int i = 0; i < numElements; i++) {
                    byte u8 = tensor.data.get(ValueLayout.JAVA_BYTE, i);
                    int exponent = (u8 & 0xFF) - 127;
                    System.out.printf("%d ", exponent);
                }
            } else if ("FP4".equals(tensor.dtype)) {
                // Find corresponding scales tensor for MXFP4 dequantization
                String scalesName = tensor.name.replace(".blocks", ".scales");
                SafetensorsLoader.WeightTensor scales = allTensors.get(scalesName);
                
                if (scales != null) {
                    try {
                        float[] dequantized = SafetensorsLoader.dequantizeMXFP4(tensor, scales);
                        int numElements = Math.min(256, dequantized.length);
                        for (int i = 0; i < numElements; i++) {
                            System.out.printf("%.4f ", dequantized[i]);
                        }
                    } catch (Exception e) {
                        System.out.print("[MXFP4 error: " + e.getMessage() + "]");
                    }
                } else {
                    System.out.print("[no scales tensor found]");
                }
            } else if ("F32".equals(tensor.dtype)) {
                int numElements = Math.min(20, (int) (tensor.data.byteSize() / 4));
                for (int i = 0; i < numElements; i++) {
                    float f32 = tensor.data.get(ValueLayout.JAVA_FLOAT, i * 4L);
                    System.out.printf("%.4f ", f32);
                }
            } else {
                System.out.print("[unsupported dtype: " + tensor.dtype + "]");
            }
            System.out.println();
        } catch (Exception e) {
            System.out.println("[error reading data: " + e.getMessage() + "]");
        }
    }
//
//    private void printTensorSample(archive.ModelLoader.WeightTensor tensor) {
//        try {
//            if ("BF16".equals(tensor.dtype)) {
//                int numElements = Math.min(10, (int) (tensor.data.byteSize() / 2));
//                System.out.print("  Sample values (BF16): ");
//                for (int i = 0; i < numElements; i++) {
//                    short bf16 = tensor.data.get(ValueLayout.JAVA_SHORT, i * 2L);
//                    float f32 = bfloat16ToFloat(bf16);
//                    System.out.printf("%.4f ", f32);
//                }
//                System.out.println();
//            } else if ("U8".equals(tensor.dtype)) {
//                int numElements = Math.min(10, (int) tensor.data.byteSize());
//                System.out.print("  Sample values (U8): ");
//                for (int i = 0; i < numElements; i++) {
//                    byte u8 = tensor.data.get(ValueLayout.JAVA_BYTE, i);
//                    float f32 = ((u8 & 0xFF) - 128.0f) / 127.0f;
//                    System.out.printf("%.4f ", f32);
//                }
//                System.out.println();
//            } else if ("FP4".equals(tensor.dtype)) {
//                int numElements = Math.min(20, (int) tensor.data.byteSize());
//                System.out.print("  Sample values (FP4): ");
//                for (int i = 0; i < numElements; i++) {
//                    byte packed = tensor.data.get(ValueLayout.JAVA_BYTE, i);
//                    float f1 = fp4ToFloat((byte) (packed & 0x0F));
//                    float f2 = fp4ToFloat((byte) ((packed >> 4) & 0x0F));
//                    System.out.printf("%.3f,%.3f ", f1, f2);
//                }
//                System.out.println();
//            } else if ("F32".equals(tensor.dtype)) {
//                int numElements = Math.min(10, (int) (tensor.data.byteSize() / 4));
//                System.out.print("  Sample values (F32): ");
//                for (int i = 0; i < numElements; i++) {
//                    float f32 = tensor.data.get(ValueLayout.JAVA_FLOAT, i * 4L);
//                    System.out.printf("%.4f ", f32);
//                }
//                System.out.println();
//            } else {
//                System.out.println("  Sample values: [unsupported dtype: " + tensor.dtype + "]");
//            }
//        } catch (Exception e) {
//            System.out.println("  Sample values: [error reading data: " + e.getMessage() + "]");
//        }
//    }

    private static float bfloat16ToFloat(short bf16) {
        int floatBits = (bf16 & 0xFFFF) << 16;
        return Float.intBitsToFloat(floatBits);
    }
    
    private static String formatBytes(long bytes) {
        if (bytes < 1024) return bytes + " B";
        if (bytes < 1024 * 1024) return String.format("%.1f KB", bytes / 1024.0);
        if (bytes < 1024 * 1024 * 1024) return String.format("%.1f MB", bytes / (1024.0 * 1024));
        return String.format("%.1f GB", bytes / (1024.0 * 1024 * 1024));
    }
}