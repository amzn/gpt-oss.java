import java.io.Closeable;
import java.io.FileInputStream;
import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Arrays;
import java.util.TreeMap;
import java.util.concurrent.CompletableFuture;
import java.util.stream.IntStream;

public class ModelBinLoader {

    public static TransformerWeights loadModelBin(String modelBinPath, GPTConfig config) {
        final Arena arena = Arena.ofShared();
        boolean isOriginalSafetensors = modelBinPath.trim().endsWith("safetensors");
        System.out.println("load isOriginalSafetensors ? " + isOriginalSafetensors);
        try (FileChannel fileChannel = FileChannel.open(Path.of(modelBinPath), StandardOpenOption.READ)) {
            // Read header length
            long fileSize = fileChannel.size();
            ByteBuffer headerLengthBuffer = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN);
            fileChannel.read(headerLengthBuffer, isOriginalSafetensors ? 0L : fileSize - 8L);
            headerLengthBuffer.flip();
            int headerLength = (int) headerLengthBuffer.getLong();
            System.out.println("headlen=" + headerLength);

            // Read header JSON stored at foot of the file
            byte[] headerBytes = new byte[headerLength];
            ByteBuffer headerBuffer = ByteBuffer.allocate(headerLength).order(ByteOrder.LITTLE_ENDIAN);
            fileChannel.read(headerBuffer, isOriginalSafetensors ? 8L : fileSize - 8L - headerLength);
            headerBuffer.flip();
            headerBuffer.get(headerBytes);
            String headerJson = new String(headerBytes);

            // Parse header and create tensors
            TreeMap<String, WeightTensor> tensors = parseHeader(headerJson, 8L + headerLength);

            TransformerWeights weights = new TransformerWeights();

            // Initialize arrays
            weights.attnNormScale = new float[config.numHiddenLayers][];
            weights.qkv = new float[config.numHiddenLayers][];
            weights.qkvBias = new float[config.numHiddenLayers][];
            weights.attnSinks = new float[config.numHiddenLayers][];
            weights.wo = new float[config.numHiddenLayers][];
            weights.oBias = new float[config.numHiddenLayers][];
            weights.mlpNormScale = new float[config.numHiddenLayers][];
            weights.mlpGateWeight = new float[config.numHiddenLayers][];
            weights.mlpGateBias = new float[config.numHiddenLayers][];
            weights.mlp1Weight = new MemorySegment[config.numHiddenLayers];
            weights.mlp2Weight = new MemorySegment[config.numHiddenLayers];
            weights.mlp1Bias = new float[config.numHiddenLayers][];
            weights.mlp2Bias = new float[config.numHiddenLayers][];
            weights.mlp1Scales = new float[config.numHiddenLayers][];
            weights.mlp2Scales = new float[config.numHiddenLayers][];

            // Load global weights (embeddings, unembeddings, final norm) in parallel
            CompletableFuture<Void> embeddingsFuture = CompletableFuture.runAsync(() -> {
                weights.embeddingWeight = loadBF16TensorsAsFloatArrays(modelBinPath,
                        tensors.get("embedding.weight").fileOffset,
                        config.vocabSize * config.hiddenSize);
            });

            CompletableFuture<Void> unembeddingsFuture = CompletableFuture.runAsync(() -> {
                weights.unembeddingWeight = loadBF16TensorsAsFloatArrays(modelBinPath,
                        tensors.get("unembedding.weight").fileOffset,
                        config.vocabSize * config.hiddenSize);
            });

            CompletableFuture<Void> normFuture = CompletableFuture.runAsync(() -> {
                weights.normScale = loadBF16TensorsAsFloatArrays(modelBinPath,
                        tensors.get("norm.scale").fileOffset, config.hiddenSize);
            });

            // Load layer weights in parallel
            CompletableFuture<Void> layersFuture = CompletableFuture.runAsync(() -> {
                IntStream.range(0, config.numHiddenLayers).parallel().forEach(layer -> {
                    loadLayerWeights(weights, modelBinPath, tensors, config, layer, fileChannel, arena);
                });
            });

            // Wait for all loading to complete
            CompletableFuture.allOf(embeddingsFuture, unembeddingsFuture, normFuture, layersFuture).join();

            weights.arena = arena;
            return weights;
        } catch (Exception e) {
            System.err.println("Error loading model " + modelBinPath + ": " + e.getMessage());
            arena.close();
            throw new RuntimeException(e);
        }
    }

    private static void loadLayerWeights(TransformerWeights weights, String modelBinPath, TreeMap<String, WeightTensor> tensors,
                                         GPTConfig config, int layer, FileChannel fileChannel, Arena arena) {
        // Attention weights
        CompletableFuture<Void> attnFuture = CompletableFuture.runAsync(() -> {
            // Attention norm
            weights.attnNormScale[layer] = loadBF16TensorsAsFloatArrays(modelBinPath,
                    tensors.get(String.format("block.%d.attn.norm.scale", layer)).fileOffset, config.hiddenSize);

            // QKV weights and biases
            int qDim = config.numAttentionHeads * config.headDim;
            int kvDim = config.numKeyValueHeads * config.headDim;
            int totalQKVSize = (qDim + kvDim * 2) * config.hiddenSize;

            weights.qkv[layer] = loadBF16TensorsAsFloatArrays(modelBinPath,
                    tensors.get(String.format("block.%d.attn.qkv.weight", layer)).fileOffset, totalQKVSize);

            int totalBiasSize = qDim + kvDim * 2;
            weights.qkvBias[layer] = loadBF16TensorsAsFloatArrays(modelBinPath,
                    tensors.get(String.format("block.%d.attn.qkv.bias", layer)).fileOffset, totalBiasSize);

            // Attention sinks and output
            weights.attnSinks[layer] = loadBF16TensorsAsFloatArrays(modelBinPath,
                    tensors.get(String.format("block.%d.attn.sinks", layer)).fileOffset, config.numAttentionHeads);
            weights.wo[layer] = loadBF16TensorsAsFloatArrays(modelBinPath,
                    tensors.get(String.format("block.%d.attn.out.weight", layer)).fileOffset,
                    config.numAttentionHeads * config.headDim * config.hiddenSize);
            weights.oBias[layer] = loadBF16TensorsAsFloatArrays(modelBinPath,
                    tensors.get(String.format("block.%d.attn.out.bias", layer)).fileOffset, config.hiddenSize);
        });

        // MLP weights
        CompletableFuture<Void> mlpFuture = CompletableFuture.runAsync(() -> {
            weights.mlpNormScale[layer] = loadBF16TensorsAsFloatArrays(modelBinPath,
                    tensors.get(String.format("block.%d.mlp.norm.scale", layer)).fileOffset, config.hiddenSize);
            weights.mlpGateWeight[layer] = loadBF16TensorsAsFloatArrays(modelBinPath,
                    tensors.get(String.format("block.%d.mlp.gate.weight", layer)).fileOffset,
                    config.numExperts * config.hiddenSize);
            weights.mlpGateBias[layer] = loadBF16TensorsAsFloatArrays(modelBinPath,
                    tensors.get(String.format("block.%d.mlp.gate.bias", layer)).fileOffset, config.numExperts);

            // MLP weight segments (keep as MemorySegment for BF16)
            try {
                weights.mlp1Weight[layer] = fileChannel.map(FileChannel.MapMode.READ_ONLY,
                        tensors.get(String.format("block.%d.mlp.mlp1_weight.blocks", layer)).fileOffset,
                        tensors.get(String.format("block.%d.mlp.mlp1_weight.blocks", layer)).size, arena);
                weights.mlp2Weight[layer] = fileChannel.map(FileChannel.MapMode.READ_ONLY,
                        tensors.get(String.format("block.%d.mlp.mlp2_weight.blocks", layer)).fileOffset,
                        tensors.get(String.format("block.%d.mlp.mlp2_weight.blocks", layer)).size, arena);
            } catch (IOException e) {
                throw new RuntimeException("Failed to memory map file " + modelBinPath + " for loading MLP weights", e);
            }

            weights.mlp1Scales[layer] = loadU8TensorsAsFloatArrays(modelBinPath,
                    tensors.get(String.format("block.%d.mlp.mlp1_weight.scales", layer)).fileOffset,
                    (int) tensors.get(String.format("block.%d.mlp.mlp1_weight.scales", layer)).size);
            weights.mlp2Scales[layer] = loadU8TensorsAsFloatArrays(modelBinPath,
                    tensors.get(String.format("block.%d.mlp.mlp2_weight.scales", layer)).fileOffset,
                    (int) tensors.get(String.format("block.%d.mlp.mlp2_weight.scales", layer)).size);

            // MLP biases
            weights.mlp1Bias[layer] = loadBF16TensorsAsFloatArrays(modelBinPath,
                    tensors.get(String.format("block.%d.mlp.mlp1_bias", layer)).fileOffset,
                    config.numExperts * config.intermediateSize * 2);
            weights.mlp2Bias[layer] = loadBF16TensorsAsFloatArrays(modelBinPath,
                    tensors.get(String.format("block.%d.mlp.mlp2_bias", layer)).fileOffset,
                    config.numExperts * config.hiddenSize);
        });

        // Wait for both attention and MLP loading to complete for this layer
        CompletableFuture.allOf(attnFuture, mlpFuture).join();
    }

    private static float[] loadBF16TensorsAsFloatArrays(String modelBinPath, long offset, int count) {
        long expectedReadBytes = (long) count * 2L;
        try (MemoryChunkReader memoryChunkReader = createMemoryChunkReader(modelBinPath, offset, expectedReadBytes)) {
            float[] tensors = new float[count];
            for (int i = 0; i < count; i++) {
                tensors[i] = memoryChunkReader.readBF16AsFloat();
            }
            return tensors;
        } catch (IOException e) {
            throw new RuntimeException("Failed to read BF16 to Float, offset=" + offset + ", expectedReadBytes="
                    + expectedReadBytes + ", count=" + count, e);
        }
    }

    private static float[] loadU8TensorsAsFloatArrays(String modelBinPath, long offset, int count) {
        long expectedReadBytes = (long) count * 1L;
        try (MemoryChunkReader memoryChunkReader = createMemoryChunkReader(modelBinPath, offset, expectedReadBytes)) {
            float[] tensors = new float[count];
            for (int i = 0; i < count; i++) {
                tensors[i] = memoryChunkReader.readU8AsFloat();
            }
            return tensors;
        } catch (IOException e) {
            throw new RuntimeException("Failed to read BF16 to Float, offset=" + offset + ", expectedReadBytes="
                    + expectedReadBytes + ", count=" + count, e);
        }
    }

    private static void validateTensorSize(WeightTensor tensor) {
        long expectedElements = 1;
        for (int dim : tensor.shape) {
            expectedElements *= dim;
        }

        long expectedSize = calculateExpectedSize(expectedElements, tensor.dtype);

        checkArgument(tensor.size == expectedSize,
                "Tensor %s size mismatch: expected %d bytes (shape=%s, dtype=%s), got %d bytes",
                tensor.name, expectedSize, Arrays.toString(tensor.shape), tensor.dtype, tensor.size);
    }

    private static long calculateExpectedSize(long elements, String dtype) {
        return switch (dtype) {
            case "BF16" -> elements * 2;
            case "FP32" -> elements * 4;
            case "FP4" -> (elements + 1) / 2; // 2 elements per byte, round up
            case "U8" -> elements;
            default -> throw new IllegalArgumentException("Unknown dtype: " + dtype);
        };
    }

    static TreeMap<String, WeightTensor> parseHeader(String headerJson, long start) {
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
                weightTensor.dtype = dtype;
                weightTensor.shape = shape;
                weightTensor.fileOffset = start + offsets[0];
                weightTensor.size = offsets[1] - offsets[0];

                // Validate bytes size against tensor shape
                validateTensorSize(weightTensor);

                result.put(name, weightTensor);
            }

            pos = defEnd + 1;
        }

        return result;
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

    private static void checkArgument(boolean expression, String errorMessageFormat, Object... errorMessageArgs) {
        if (!expression) {
            throw new IllegalArgumentException(String.format(errorMessageFormat, errorMessageArgs));
        }
    }

    public static class WeightTensor {
        public String name;
        public String dtype;
        public int[] shape;
        public MemorySegment data;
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

    static MemoryChunkReader createMemoryChunkReader(String modelBinPath, long pos, long len) throws IOException {
        return new MemoryChunkReader(modelBinPath, pos, len);
    }

    static class MemoryChunkReader implements Closeable {

        public static final int MAX_BATCH_READ_BYTES = 4 * 1024 * 1024;

        String filePath;
        long pos;
        long len;
        FileChannel fileChannel;
        ByteBuffer buf;

        public MemoryChunkReader(String filePath, long pos, long len) throws IOException {
            this.filePath = filePath;
            this.pos = pos;
            this.len = len;
            this.fileChannel = new FileInputStream(filePath).getChannel();
            this.fileChannel.position(pos);
            this.buf = ByteBuffer.allocate(Math.min((int) len, MAX_BATCH_READ_BYTES));
            this.buf.order(ByteOrder.LITTLE_ENDIAN);
            doRead();
        }

        private void doRead() {
            try {
                fileChannel.read(buf);
                buf.flip();
            } catch (IOException e) {
                throw new RuntimeException("Failed to read model checkpoint file due to " + e.getMessage()
                        + ", startPos=" + pos + ", expectedReadBytes=" + len + ", actualPos" + buf.position(), e);
            }
        }

        float readBF16AsFloat() {
            if (buf.position() == buf.limit()) {
                buf.clear();
                doRead();
            }
            return Float.intBitsToFloat((buf.getShort() & 0xFFFF) << 16);
        }

        float readU8AsFloat() {
            if (buf.position() == buf.limit()) {
                buf.clear();
                doRead();
            }
            int scaleU8 = buf.get() & 0xFF;
            float scale = Math.scalb(1.0f, scaleU8 - 127);
            return scale;
        }

        @Override
        public void close() throws IOException {
            if (fileChannel != null) {
                fileChannel.close();
            }
        }
    }
}