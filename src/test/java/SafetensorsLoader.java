import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;
import java.util.TreeMap;

public class SafetensorsLoader {

    private static final float[] FP4_VALUES = {
            +0.0f, +0.5f, +1.0f, +1.5f, +2.0f, +3.0f, +4.0f, +6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };

    /**
     * Dequantize MXFP4 tensor using blocks and scales
     * MXFP4 format: 32 FP4 values per block (16 bytes), 1 scale per block
     * @param blocks the FP4 blocks tensor
     * @param scales the UE8 scales tensor
     * @return Dequantized float array
     */
    public static float[] dequantizeMXFP4(WeightTensor blocks, WeightTensor scales) {
        if (blocks == null || scales == null) {
            return null;
        }

        if (!"FP4".equals(blocks.dtype) || !"UE8".equals(scales.dtype)) {
            throw new IllegalArgumentException("Expected FP4 blocks and UE8 scales");
        }

        long numBlockBytes = blocks.data.byteSize();
        long numScales = scales.data.byteSize();
        
        // MXFP4: 16 bytes per block, 1 scale per block
        long expectedScales = numBlockBytes / 16;
        if (numScales != expectedScales) {
            throw new IllegalArgumentException("MXFP4 size mismatch: " + numBlockBytes + " block bytes needs " + expectedScales + " scales, got " + numScales);
        }

        long outputSize = numBlockBytes * 2; // 2 FP4 values per byte
        float[] result = new float[(int) outputSize];

        for (int blockIdx = 0; blockIdx < numScales; blockIdx++) {
            // Get scale for this block
            byte scaleU8 = scales.data.get(ValueLayout.JAVA_BYTE, blockIdx);
            int exponent = (scaleU8 & 0xFF) - 127;
            // Math.pow(2.0, exponent) works but is slower. Since exponent is an integer, you can use Math.scalb(1.0f, exponent) (Java’s equivalent of C’s ldexp) for faster and exact power-of-two scaling:
            // float scale = Math.scalb(1.0f, exponent);
            // float scale = (float) Math.pow(2.0, exponent);
            float scale = Math.scalb(1.0f, exponent);

            // Process 16 bytes in this block
            int blockStart = blockIdx * 16;
            for (int byteIdx = 0; byteIdx < 16; byteIdx++) {
                byte packedFP4 = blocks.data.get(ValueLayout.JAVA_BYTE, blockStart + byteIdx);
                
                // Extract nibbles and apply scale
                int idxLo = packedFP4 & 0x0F;
                int idxHi = (packedFP4 >> 4) & 0x0F;
                
                int outputIdx = (blockStart + byteIdx) * 2;
                result[outputIdx] = FP4_VALUES[idxLo] * scale;
                result[outputIdx + 1] = FP4_VALUES[idxHi] * scale;
            }
        }

        return result;
    }

    public static class WeightTensor {
        public String name;
        public String dtype;
        public int[] shape;
        public MemorySegment data;
        // relative offset, does not count into 8 + header length
        // the original offset format is start -> end, here we do a simple calculation
        public long fileOffset;
        public long size;

        @Override
        public String toString() {
            return "WeightTensor{" +
                    "name='" + name + '\'' +
                    ", dtype='" + dtype + '\'' +
                    ", shape=" + Arrays.toString(shape) +
                    ", data=" + data +
                    ", fileOffset=" + fileOffset +
                    ", size=" + size +
                    '}';
        }
    }

    public static class ModelWeights {
        public TreeMap<String, WeightTensor> tensors;
        public Arena arena; // Keep arena alive
    }

    public static ModelWeights loadModel(String modelDir) throws IOException {
        Map<String, String> dtypes = loadDtypes(modelDir + "/dtypes.json");
        ModelWeights weights = loadSafeTensorsWithArena(modelDir + "/model.safetensors", dtypes);
        return weights;
    }

    private static ModelWeights loadSafeTensorsWithArena(String filePath, Map<String, String> dtypes) throws IOException {
        Arena arena = Arena.ofShared();
        try (FileChannel channel = FileChannel.open(Path.of(filePath), StandardOpenOption.READ)) {
            MemorySegment fileSegment = channel.map(FileChannel.MapMode.READ_ONLY, 0, channel.size(), arena);

            // Read header length (first 8 bytes)
            long headerLength = fileSegment.get(ValueLayout.JAVA_LONG_UNALIGNED, 0);

            // Read header JSON
            byte[] headerBytes = new byte[(int) headerLength];
            MemorySegment.copy(fileSegment, ValueLayout.JAVA_BYTE, 8, headerBytes, 0, (int) headerLength);
            String headerJson = new String(headerBytes);

            // Parse header and create tensors
            TreeMap<String, WeightTensor> tensors = parseHeader(headerJson, dtypes);

            // Validate tensor consistency between dtypes and safetensors header
            validateTensorConsistency(tensors, dtypes);

            long dataStart = 8 + headerLength;

            // load data
            for (Map.Entry<String, WeightTensor> entry : tensors.entrySet()) {
                WeightTensor weightTensor = entry.getValue();
                long offset = dataStart + weightTensor.fileOffset;
                long size = weightTensor.size;
                MemorySegment tensorData = fileSegment.asSlice(offset, size);
                weightTensor.data = tensorData;
            }

            ModelWeights result = new ModelWeights();
            result.tensors = tensors;
            result.arena = arena;
            return result;
        }
    }

    private static TreeMap<String, WeightTensor> parseHeader(String headerJson, Map<String, String> dtypes) {
        TreeMap<String, WeightTensor> result = new TreeMap<>();

        // Find all tensor entries using regex-like approach
        int pos = 0;
        while (pos < headerJson.length()) {
            // Find next tensor name
            int nameStart = headerJson.indexOf("\"", pos);
            if (nameStart == -1) break;

            int nameEnd = headerJson.indexOf("\"", nameStart + 1);
            if (nameEnd == -1) break;

            String name = headerJson.substring(nameStart + 1, nameEnd);

            // Skip metadata entries
            if ("__metadata__".equals(name)) {
                pos = nameEnd + 1;
                continue;
            }

            // Find the tensor definition
            int defStart = headerJson.indexOf("{", nameEnd);
            if (defStart == -1) break;

            int defEnd = findMatchingBrace(headerJson, defStart);
            if (defEnd == -1) break;

            String tensorDef = headerJson.substring(defStart, defEnd + 1);

            // Extract dtype, shape, and offsets
            String dtype = extractJsonString(tensorDef, "dtype");
            int[] shape = extractJsonIntArray(tensorDef, "shape");
            long[] offsets = extractJsonLongArray(tensorDef, "data_offsets");

            if (!dtype.isEmpty() && shape.length > 0 && offsets.length == 2) {
                WeightTensor weightTensor = new WeightTensor();
                weightTensor.name = name;
                weightTensor.dtype = dtypes.getOrDefault(name, dtype);
                weightTensor.shape = shape;
                weightTensor.fileOffset = offsets[0];
                weightTensor.size = offsets[1] - offsets[0];
                result.put(name, weightTensor);
            }

            pos = defEnd + 1;
        }

        return result;
    }
    
    private static Map<String, String> loadDtypes(String dtypesPath) throws IOException {
        String content = Files.readString(Path.of(dtypesPath));
        Map<String, String> dtypes = new HashMap<>();

        // Simple JSON parsing for key-value pairs
        content = content.trim();
        if (content.startsWith("{") && content.endsWith("}")) {
            content = content.substring(1, content.length() - 1);
            String[] pairs = content.split(",\\s*");
            for (String pair : pairs) {
                String[] kv = pair.split(":\\s*");
                if (kv.length == 2) {
                    String key = kv[0].trim().replaceAll("^\"|\"$", "");
                    String value = kv[1].trim().replaceAll("^\"|\"$", "");
                    dtypes.put(key, value);
                }
            }
        }
        return dtypes;
    }

    private static void validateTensorConsistency(TreeMap<String, WeightTensor> tensors, Map<String, String> dtypes) throws IOException {
        // Check that all tensors in dtypes exist in safetensors header
        for (String dtypeName : dtypes.keySet()) {
            if (!tensors.containsKey(dtypeName)) {
                throw new IOException("Tensor '" + dtypeName + "' found in dtypes.json but not in safetensors header");
            }
        }

        // Check that all tensors in safetensors header exist in dtypes
        for (String tensorName : tensors.keySet()) {
            if (!dtypes.containsKey(tensorName)) {
                throw new IOException("Tensor '" + tensorName + "' found in safetensors header but not in dtypes.json");
            }
        }
    }

    private static int findMatchingBrace(String json, int start) {
        int braceCount = 1;
        for (int i = start + 1; i < json.length(); i++) {
            if (json.charAt(i) == '{') braceCount++;
            else if (json.charAt(i) == '}') braceCount--;
            if (braceCount == 0) return i;
        }
        return -1;
    }

    private static String extractJsonString(String json, String key) {
        String pattern = "\"" + key + "\":\"";
        int start = json.indexOf(pattern);
        if (start == -1) return "";

        start += pattern.length();
        int end = json.indexOf("\"", start);
        return end == -1 ? "" : json.substring(start, end);
    }

    private static int[] extractJsonIntArray(String json, String key) {
        String pattern = "\"" + key + "\":[";
        int start = json.indexOf(pattern);
        if (start == -1) return new int[0];

        start += pattern.length();
        int end = json.indexOf("]", start);
        if (end == -1) return new int[0];

        String arrayContent = json.substring(start, end);
        if (arrayContent.isEmpty()) return new int[0];

        String[] parts = arrayContent.split(",");
        int[] result = new int[parts.length];
        for (int i = 0; i < parts.length; i++) {
            result[i] = Integer.parseInt(parts[i].trim());
        }
        return result;
    }

    private static long[] extractJsonLongArray(String json, String key) {
        String pattern = "\"" + key + "\":[";
        int start = json.indexOf(pattern);
        if (start == -1) return new long[0];

        start += pattern.length();
        int end = json.indexOf("]", start);
        if (end == -1) return new long[0];

        String arrayContent = json.substring(start, end);
        if (arrayContent.isEmpty()) return new long[0];

        String[] parts = arrayContent.split(",");
        long[] result = new long[parts.length];
        for (int i = 0; i < parts.length; i++) {
            result[i] = Long.parseLong(parts[i].trim());
        }
        return result;
    }
}