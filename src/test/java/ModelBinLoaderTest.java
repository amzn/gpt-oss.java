import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.TreeMap;

import static org.junit.jupiter.api.Assertions.*;

class ModelBinLoaderTest {

    @TempDir
    Path tempDir;

    private Path testModelPath;

    @BeforeEach
    void setUp() {
        testModelPath = tempDir.resolve("test_model.bin");
    }

    @Test
    void testLoadModelBin_ValidFile() throws IOException {
        createTestModelFile();
        GPTConfig smallConfig = new GPTConfig("TEST-MODEL-SMALL-SIZE");
        System.out.println(smallConfig);
        smallConfig.vocabSize = 10;
        smallConfig.hiddenSize = 4;
        smallConfig.numHiddenLayers = 1;
        smallConfig.numAttentionHeads = 2;
        smallConfig.headDim = 2;
        smallConfig.numExperts = 2;
        smallConfig.intermediateSize = 8;
        smallConfig.numKeyValueHeads = 2;

        TransformerWeights weights = ModelBinLoader.loadModelBin(testModelPath.toString(), smallConfig);

        // Validate weights object is not null
        assertNotNull(weights);

        // Validate norm.scale values (0.25f)
        assertNotNull(weights.normScale);
        assertEquals(4, weights.normScale.length);
        assertEquals(0.25f, weights.normScale[0], 0.001f);
        assertEquals(0.25f, weights.normScale[3], 0.001f);

        // Validate block.0.attn.norm.scale values (1.0f)
        assertNotNull(weights.attnNormScale);
        assertEquals(1, weights.attnNormScale.length);
        assertEquals(4, weights.attnNormScale[0].length);
        assertEquals(1.0f, weights.attnNormScale[0][0], 0.001f);
        assertEquals(1.0f, weights.attnNormScale[0][3], 0.001f);

        // Validate block.0.attn.qkv.weight values (1.0f)
        assertNotNull(weights.qkv);
        assertEquals(1, weights.qkv.length);
        assertEquals(48, weights.qkv[0].length);
        assertEquals(0.5f, weights.qkv[0][0], 0.001f);
        assertEquals(0.5f, weights.qkv[0][40], 0.001f);

        // Validate block.0.attn.qkv.bias values (0.25f)
        assertNotNull(weights.qkvBias);
        assertEquals(1, weights.qkvBias.length);
        assertEquals(12, weights.qkvBias[0].length);
        assertEquals(0.25f, weights.qkvBias[0][0], 0.001f);
        assertEquals(0.25f, weights.qkvBias[0][7], 0.001f);

        // Validate block.0.attn.sinks values (1.0f)
        assertNotNull(weights.attnSinks);
        assertEquals(1, weights.attnSinks.length);
        assertEquals(2, weights.attnSinks[0].length);
        assertEquals(1.0f, weights.attnSinks[0][0], 0.001f);
        assertEquals(1.0f, weights.attnSinks[0][1], 0.001f);

        // Validate block.0.attn.out.bias values (0.25f)
        assertNotNull(weights.oBias);
        assertEquals(1, weights.oBias.length);
        assertEquals(4, weights.oBias[0].length);
        assertEquals(0.25f, weights.oBias[0][0], 0.001f);
        assertEquals(0.25f, weights.oBias[0][3], 0.001f);

        // Validate block.0.mlp.norm.scale values (1.0f)
        assertNotNull(weights.mlpNormScale);
        assertEquals(1, weights.mlpNormScale.length);
        assertEquals(4, weights.mlpNormScale[0].length);
        assertEquals(1.0f, weights.mlpNormScale[0][0], 0.001f);
        assertEquals(1.0f, weights.mlpNormScale[0][3], 0.001f);

        // Validate block.0.mlp.gate.bias values (0.25f)
        assertNotNull(weights.mlpGateBias);
        assertEquals(1, weights.mlpGateBias.length);
        assertEquals(2, weights.mlpGateBias[0].length);
        assertEquals(0.25f, weights.mlpGateBias[0][0], 0.001f);
        assertEquals(0.25f, weights.mlpGateBias[0][1], 0.001f);

        // Validate block.0.mlp.mlp1_bias values (0.25f)
        assertNotNull(weights.mlp1Bias);
        assertEquals(1, weights.mlp1Bias.length);
        assertEquals(32, weights.mlp1Bias[0].length);
        assertEquals(0.25f, weights.mlp1Bias[0][0], 0.001f);
        assertEquals(0.25f, weights.mlp1Bias[0][15], 0.001f);

        // Validate block.0.mlp.mlp2_bias values (0.25f)
        assertNotNull(weights.mlp2Bias);
        assertEquals(1, weights.mlp2Bias.length);
        assertEquals(8, weights.mlp2Bias[0].length);
        assertEquals(0.25f, weights.mlp2Bias[0][0], 0.001f);
        assertEquals(0.25f, weights.mlp2Bias[0][7], 0.001f);

        // Validate embedding/unembedding weights are float arrays
        assertNotNull(weights.embeddingWeight);
        assertEquals(40, weights.embeddingWeight.length); // 10 * 4
        assertEquals(1.0f, weights.embeddingWeight[0], 0.001f);
        assertEquals(1.0f, weights.embeddingWeight[39], 0.001f);
        
        assertNotNull(weights.unembeddingWeight);
        assertEquals(40, weights.unembeddingWeight.length); // 10 * 4
        assertEquals(0.5f, weights.unembeddingWeight[0], 0.001f);
        assertEquals(0.5f, weights.unembeddingWeight[39], 0.001f);
        
        // Validate MLP MemorySegments are not null
        assertNotNull(weights.mlp1Weight);
        assertNotNull(weights.mlp2Weight);
    }

    @Test
    void testLoadModelBin_FileNotFound() {
        Path nonExistentPath = tempDir.resolve("nonexistent.bin");

        assertThrows(RuntimeException.class, () ->
                ModelBinLoader.loadModelBin(nonExistentPath.toString(), new GPTConfig("THIS_IS_SIZE")));
    }

    @Test
    void testParseHeader_ValidJson() {
        String headerJson = """
                {
                    "block.0.attn.norm.scale":{
                       "dtype":"BF16",
                       "shape":[
                          2880
                       ],
                       "data_offsets":[
                          0,
                          5760
                       ]
                    },
                    "block.10.attn.qkv.weight":{
                       "dtype":"BF16",
                       "shape":[
                          5120,
                          2880
                       ],
                       "data_offsets":[
                          131313024,
                          160804224
                       ]
                    }
                }""";

        TreeMap<String, ModelBinLoader.WeightTensor> tensors = ModelBinLoader.parseHeader(headerJson, 8L);

        assertEquals(2, tensors.size());
        assertTrue(tensors.containsKey("block.0.attn.norm.scale"));
        assertTrue(tensors.containsKey("block.10.attn.qkv.weight"));

        ModelBinLoader.WeightTensor tensor = tensors.get("block.0.attn.norm.scale");
        assertEquals("BF16", tensor.dtype);
        assertArrayEquals(new int[]{2880}, tensor.shape);
        assertEquals(8, tensor.fileOffset);
        assertEquals(5760, tensor.size);

        ModelBinLoader.WeightTensor tensor2 = tensors.get("block.10.attn.qkv.weight");
        assertEquals("BF16", tensor2.dtype);
        assertArrayEquals(new int[]{5120, 2880}, tensor2.shape);
        assertEquals(131313032, tensor2.fileOffset);
        assertEquals(160804224 - 131313024, tensor2.size);
    }

    @Test
    void testBF16ToFloat() {
        short[] bf16Values = {
                (short) 0x0000, // 0.0
                (short) 0x3F80, // 1.0
                (short) 0x4000, // 2.0
                (short) 0xC000, // -2.0
                (short) 0x7F80, // +Infinity
                (short) 0xFF80  // -Infinity
        };

        float[] expected = {0.0f, 1.0f, 2.0f, -2.0f, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY};

        for (int i = 0; i < bf16Values.length; i++) {
            int bits = (bf16Values[i] & 0xFFFF) << 16;
            float result = Float.intBitsToFloat(bits);
            if (Float.isInfinite(expected[i])) {
                assertTrue(Float.isInfinite(result) && Math.signum(result) == Math.signum(expected[i]));
            } else {
                assertEquals(expected[i], result, 0.001f);
            }
        }
    }

    @Test
    public void testBF16ToFloatMmap() {
        try (Arena arena = Arena.ofConfined()) {
            // Allocate space for 2 shorts (4 bytes)
            MemorySegment segment = arena.allocate(4);

            // bf16(1.0) = 0x3F80 -> stored as short
            short bf16_one = (short)0x3F80;
            segment.set(ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN), 0, bf16_one);

            // bf16(2.0) = 0x4000
            short bf16_two = (short)0x4000;
            segment.set(ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN), 2, bf16_two);

            float[] result = new float[2];
            for (int i = 0; i < 2; i++) {
                short bf16 = segment.get(ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN), i * 2L);
                int bits = (bf16 & 0xFFFF) << 16;
                result[i] = Float.intBitsToFloat(bits);
            }

            assertEquals(1.0f, result[0], 1e-6f);
            assertEquals(2.0f, result[1], 1e-6f);
        }
    }


    private void createTestModelFile() throws IOException {
        // Create a minimal test model with proper structure
        ByteBuffer buffer = ByteBuffer.allocate(32768).order(ByteOrder.LITTLE_ENDIAN);
        ByteBuffer writeBuffer = ByteBuffer.allocate(32768).order(ByteOrder.LITTLE_ENDIAN);

        int offset = 0;

        // embedding.weight: [vocabSize, hiddenSize] = [10, 4] = 40 * 2 bytes
        for (int i = 0; i < 40; i++) {
            buffer.putShort((short) 0x3F80); // 1.0f in BF16
        }
        offset += 80;
        int embeddingEnd = offset;

        // unembedding.weight: [vocabSize, hiddenSize] = [10, 4] = 40 * 2 bytes
        for (int i = 0; i < 40; i++) {
            buffer.putShort((short) 0x3F00); // 0.5f in BF16
        }
        offset += 80;
        int unembeddingEnd = offset;

        // norm.scale: [hiddenSize] = [4] = 4 * 2 bytes
        for (int i = 0; i < 4; i++) {
            buffer.putShort((short) 0x3E80); // 0.25f in BF16
        }
        offset += 8;
        int normEnd = offset;

        // block.0.attn.norm.scale: [hiddenSize] = [4] = 4 * 2 bytes
        for (int i = 0; i < 4; i++) {
            buffer.putShort((short) 0x3F80); // 1.0f in BF16
        }
        offset += 8;
        int attnNormEnd = offset;

        // block.0.attn.qkv.weight: [hiddenSize, qkvSize] = [4, 12] = 48 * 2 bytes
        for (int i = 0; i < 48; i++) {
            buffer.putShort((short) 0x3F00); // 0.5f in BF16
        }
        offset += 96;
        int qkvWeightEnd = offset;

        // block.0.attn.qkv.bias: [qkvSize] = [12] = 12 * 2 bytes
        for (int i = 0; i < 12; i++) {
            buffer.putShort((short) 0x3E80); // 0.25f in BF16
        }
        offset += 24;
        int qkvBiasEnd = offset;

        // block.0.attn.sinks: [num_attention_heads] = [2] = 2 * 2 bytes
        for (int i = 0; i < 2; i++) {
            buffer.putShort((short) 0x3F80); // 1.0f in BF16
        }
        offset += 4;
        int sinksEnd = offset;

        // block.0.attn.out.weight: [num_attention_heads * headDim, hiddenSize] = [4, 4] = 16 * 2 bytes
        for (int i = 0; i < 16; i++) {
            buffer.putShort((short) 0x3F00); // 0.5f in BF16
        }
        offset += 32;
        int outWeightEnd = offset;

        // block.0.attn.out.bias: [hiddenSize] = [4] = 4 * 2 bytes
        for (int i = 0; i < 4; i++) {
            buffer.putShort((short) 0x3E80); // 0.25f in BF16
        }
        offset += 8;
        int outBiasEnd = offset;

        // block.0.mlp.norm.scale: [hiddenSize] = [4] = 4 * 2 bytes
        for (int i = 0; i < 4; i++) {
            buffer.putShort((short) 0x3F80); // 1.0f in BF16
        }
        offset += 8;
        int mlpNormEnd = offset;

        // block.0.mlp.gate.weight: [numExperts, hiddenSize] = [2, 4] = 8 * 2 bytes
        for (int i = 0; i < 8; i++) {
            buffer.putShort((short) 0x3F00); // 0.5f in BF16
        }
        offset += 16;
        int gateWeightEnd = offset;

        // block.0.mlp.gate.bias: [numExperts] = [2] = 2 * 2 bytes
        for (int i = 0; i < 2; i++) {
            buffer.putShort((short) 0x3E80); // 0.25f in BF16
        }
        offset += 4;
        int gateBiasEnd = offset;

        // block.0.mlp.mlp1_weight.blocks: [numExperts, intermediateSize, 1, 2] = 32 * 2 bytes
        for (int i = 0; i < 32; i++) {
            buffer.putShort((short) 0x3F00); // 0.5f in BF16
        }
        offset += 64;
        int mlp1WeightEnd = offset;

        // block.0.mlp.mlp1_bias: [numExperts, intermediateSize] = [2, 8] = 16 * 2 bytes
        for (int i = 0; i < 16; i++) {
            buffer.putShort((short) 0x3E80); // 0.25f in BF16
        }
        offset += 32;
        int mlp1BiasEnd = offset;

        // block.0.mlp.mlp2_weight.blocks: [numExperts, hiddenSize, 1, 2] = 16 * 2 bytes
        for (int i = 0; i < 16; i++) {
            buffer.putShort((short) 0x3F00); // 0.5f in BF16
        }
        offset += 32;
        int mlp2WeightEnd = offset;

        // block.0.mlp.mlp2_bias: [numExperts, hiddenSize] = [2, 4] = 8 * 2 bytes
        for (int i = 0; i < 8; i++) {
            buffer.putShort((short) 0x3E80); // 0.25f in BF16
        }
        offset += 16;
        int mlp2BiasEnd = offset;

        // block.0.mlp.mlp1_weight.scales: [numExperts, intermediateSize, 1] = [2, 8, 1] = 16 bytes
        for (int i = 0; i < 16; i++) {
            buffer.put((byte) 0x80); // U8 scale value
        }
        offset += 16;
        int mlp1ScalesEnd = offset;

        // block.0.mlp.mlp2_weight.scales: [numExperts, hiddenSize, 1] = [2, 4, 1] = 8 bytes
        for (int i = 0; i < 8; i++) {
            buffer.put((byte) 0x80); // U8 scale value
        }
        offset += 8;
        int mlp2ScalesEnd = offset;

        // Create JSON header
        String headerJson = String.format("""
                        {
                            "embedding.weight": {
                                "dtype":"BF16",
                                "shape":[10, 4],
                                "data_offsets":[0, %d]
                            },
                            "unembedding.weight": {
                                "dtype":"BF16",
                                "shape":[10, 4],
                                "data_offsets":[%d, %d]
                            },
                            "norm.scale": {
                                "dtype":"BF16",
                                "shape":[4],
                                "data_offsets":[%d, %d]
                            },
                            "block.0.attn.norm.scale": {
                                "dtype":"BF16",
                                "shape":[4],
                                "data_offsets":[%d, %d]
                            },
                            "block.0.attn.qkv.weight": {
                                "dtype":"BF16",
                                "shape":[12, 4],
                                "data_offsets":[%d, %d]
                            },
                            "block.0.attn.qkv.bias": {
                                "dtype":"BF16",
                                "shape":[12],
                                "data_offsets":[%d, %d]
                            },
                            "block.0.attn.sinks": {
                                "dtype":"BF16",
                                "shape":[2],
                                "data_offsets":[%d, %d]
                            },
                            "block.0.attn.out.weight": {
                                "dtype":"BF16",
                                "shape":[4, 4],
                                "data_offsets":[%d, %d]
                            },
                            "block.0.attn.out.bias": {
                                "dtype":"BF16",
                                "shape":[4],
                                "data_offsets":[%d, %d]
                            },
                            "block.0.mlp.norm.scale": {
                                "dtype":"BF16",
                                "shape":[4],
                                "data_offsets":[%d, %d]
                            },
                            "block.0.mlp.gate.weight": {
                                "dtype":"BF16",
                                "shape":[2, 4],
                                "data_offsets":[%d, %d]
                            },
                            "block.0.mlp.gate.bias": {
                                "dtype":"BF16",
                                "shape":[2],
                                "data_offsets":[%d, %d]
                            },
                            "block.0.mlp.mlp1_weight.blocks": {
                                "dtype":"BF16",
                                "shape":[2, 8, 1, 2],
                                "data_offsets":[%d, %d]
                            },
                            "block.0.mlp.mlp1_bias": {
                                "dtype":"BF16",
                                "shape":[2, 8],
                                "data_offsets":[%d, %d]
                            },
                            "block.0.mlp.mlp2_weight.blocks": {
                                "dtype":"BF16",
                                "shape":[2, 4, 1, 2],
                                "data_offsets":[%d, %d]
                            },
                            "block.0.mlp.mlp2_bias": {
                                "dtype":"BF16",
                                "shape":[2, 4],
                                "data_offsets":[%d, %d]
                            },
                            "block.0.mlp.mlp1_weight.scales": {
                                "dtype":"U8",
                                "shape":[2, 8, 1],
                                "data_offsets":[%d, %d]
                            },
                            "block.0.mlp.mlp2_weight.scales": {
                                "dtype":"U8",
                                "shape":[2, 4, 1],
                                "data_offsets":[%d, %d]
                            }
                        }""",
                embeddingEnd, embeddingEnd, unembeddingEnd, unembeddingEnd, normEnd,
                normEnd, attnNormEnd, attnNormEnd, qkvWeightEnd, qkvWeightEnd, qkvBiasEnd,
                qkvBiasEnd, sinksEnd, sinksEnd, outWeightEnd, outWeightEnd, outBiasEnd,
                outBiasEnd, mlpNormEnd, mlpNormEnd, gateWeightEnd, gateWeightEnd, gateBiasEnd,
                gateBiasEnd, mlp1WeightEnd, mlp1WeightEnd, mlp1BiasEnd, mlp1BiasEnd, mlp2WeightEnd,
                mlp2WeightEnd, mlp2BiasEnd, mlp2BiasEnd, mlp1ScalesEnd, mlp1ScalesEnd, mlp2ScalesEnd);

        byte[] headerBytes = headerJson.getBytes();

        // Write header length (8 bytes)
        writeBuffer.putLong(headerBytes.length);

        // Write header
        writeBuffer.put(headerBytes);

        buffer.flip();
        writeBuffer.put(buffer);

        // Write to file
        try (FileChannel channel = FileChannel.open(testModelPath, StandardOpenOption.CREATE, StandardOpenOption.WRITE)) {
            writeBuffer.flip();
            channel.write(writeBuffer);
        }
    }
}