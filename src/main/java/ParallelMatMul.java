import jdk.incubator.vector.*;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.stream.IntStream;

/**
 * Parallel matrix multiplication using vectorized operations
 */
public class ParallelMatMul {

    private static final VectorSpecies<Byte> B_SPECIES = ByteVector.SPECIES_128;
    public static final VectorSpecies<Float> F_SPECIES = FloatVector.SPECIES_PREFERRED;
    private static final VectorSpecies<Short> S_SPECIES_HALF = VectorShape.forBitSize(F_SPECIES.vectorBitSize() / 2).withLanes(short.class);
    private static final VectorSpecies<Integer> I_SPECIES = IntVector.SPECIES_PREFERRED;

    /* https://github.com/openai/gpt-oss/blob/main/gpt_oss/torch/weights.py */
    private static final float[] MXFP4_VALUES = {
            +0.0f, +0.5f, +1.0f, +1.5f, +2.0f, +3.0f, +4.0f, +6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };

    /**
     * MXFP4_BYTES contains values that are 10x larger than the actual {@link #MXFP4_VALUES}.
     *
     * <p>Since Java Vector API <code>ByteVector.rearrange()</code> can only use byte values as lookup indices, but
     * MXFP4 values like 0.5f, 1.5f cannot be directly stored as bytes, so here, we store 5, 15 (10x scaled) as bytes,
     * then multiply by 0.1 during runtime lookup.
     *
     * <p>In addition, in order to eliminates the need for 0.1 multiplication during every MXFP4 dot product
     * computation, the 0.1 factor is applied once during model loading rather than repeatedly during inference.
     * You can check out {@link ModelBinLoader#loadU8TensorsAsFloatArrays(String, long, int)} to see each scale is
     * multiplied by 0.1 and store the pre-scaled values in mlp1Scales[] and mlp2Scales[] arrays.
     */
    private static final byte[] MXFP4_BYTES = {
            0, 5, 10, 15, 20, 30, 40, 60,
            0, -5, -10, -15, -20, -30, -40, -60
    };
    private static final ByteVector MXFP4_BYTE_TABLE = ByteVector.fromArray(B_SPECIES, MXFP4_BYTES, 0);

    /**
     * Performs parallel matrix-vector multiplication: result = W × x
     */
    public static float[] matmul(float[] x, float[] w, int n, int d) {
        float[] result = new float[d];
        matmul(x, w, n, d, result);
        return result;
    }

    public static void matmul(float[] x, float[] w, int n, int d, float[] result) {
        IntStream.range(0, d).parallel().forEach(i -> {
            result[i] = vectorizedMatmul(w, x, i * n, n);
            /*
            float val = 0.0f;
            for (int j = 0; j < n; j++) {
                val += w[i * n + j] * x[j];
            }
            result[i] = val;
            */
        });
    }

    /**
     * SIMD-optimized dot product computation: a[aOffset:aOffset+bound] · b[0:bound]
     * <p>
     * Vectorization Strategy:
     * - 4x loop unrolling with independent accumulators for ILP
     * - SIMD operations process multiple elements per instruction
     * - Scalar fallback for remaining elements
     *
     * @param a       First array (matrix row)
     * @param b       Second array (input vector)
     * @param aOffset Starting offset in array a
     * @param bound   Number of elements to process
     * @return Dot product result
     */
    static float vectorizedMatmul(float[] a, float[] b, int aOffset, int bound) {
        int i = 0;
        float res = 0.0F;

        if (bound >= F_SPECIES.length()) {
            FloatVector acc1 = FloatVector.zero(F_SPECIES);
            FloatVector acc2 = FloatVector.zero(F_SPECIES);
            FloatVector acc3 = FloatVector.zero(F_SPECIES);
            FloatVector acc4 = FloatVector.zero(F_SPECIES);

            int upperBound = F_SPECIES.loopBound(bound - 4 * F_SPECIES.length());
            for (; i <= upperBound; i += 4 * F_SPECIES.length()) {
                FloatVector a1 = FloatVector.fromArray(F_SPECIES, a, aOffset + i);
                FloatVector b1 = FloatVector.fromArray(F_SPECIES, b, i);
                acc1 = acc1.add(a1.mul(b1));

                FloatVector a2 = FloatVector.fromArray(F_SPECIES, a, aOffset + i + F_SPECIES.length());
                FloatVector b2 = FloatVector.fromArray(F_SPECIES, b, i + F_SPECIES.length());
                acc2 = acc2.add(a2.mul(b2));

                FloatVector a3 = FloatVector.fromArray(F_SPECIES, a, aOffset + i + 2 * F_SPECIES.length());
                FloatVector b3 = FloatVector.fromArray(F_SPECIES, b, i + 2 * F_SPECIES.length());
                acc3 = acc3.add(a3.mul(b3));

                FloatVector a4 = FloatVector.fromArray(F_SPECIES, a, aOffset + i + 3 * F_SPECIES.length());
                FloatVector b4 = FloatVector.fromArray(F_SPECIES, b, i + 3 * F_SPECIES.length());
                acc4 = acc4.add(a4.mul(b4));
            }

            FloatVector res1 = acc1.add(acc2);
            FloatVector res2 = acc3.add(acc4);
            res += res1.add(res2).reduceLanes(VectorOperators.ADD);
        }

        for (; i < bound; i++) {
            res += a[aOffset + i] * b[i];
        }
        return res;
    }

    /**
     * Multiply expert weight matrix (rows x cols) by input vector (length cols).
     *
     * <p>Memory Layout: [Expert₀][Expert₁]...[Expertₙ] where each expert is [rows×cols] BF16 matrix
     *
     * <p>Computes: result = Expert[expertIdx] × input vector
     *
     * @param vec              input vector length == cols (float32)
     * @param allExpertWeights MemorySegment storing BF16 values for all experts
     * @param expertIdx        which expert to use
     * @param rows             number of rows in the expert matrix (output dim)
     * @param cols             number of cols in the expert matrix (input dim)
     * @return Output vector of size rows
     */
    @Deprecated
    public static float[] matmulBF16ExpertVec(final float[] vec,
                                              final MemorySegment allExpertWeights,
                                              final int expertIdx,
                                              final int rows,
                                              final int cols) {
        final float[] out = new float[rows];
        final long expertOffset = (long) expertIdx * rows * cols * 2L;
        final long colsBytes = (long) cols * 2L;

        if (rows >= 32) {
            IntStream.range(0, rows).parallel().forEach(r -> {
                out[r] = vectorizedBF16DotProduct(vec, allExpertWeights,
                        expertOffset + (long) r * colsBytes, cols);
            });
        } else {
            for (int r = 0; r < rows; r++) {
                out[r] = vectorizedBF16DotProduct(vec, allExpertWeights,
                        expertOffset + (long) r * colsBytes, cols);
            }
        }
        return out;
    }

    @Deprecated
    private static float vectorizedBF16DotProduct(final float[] vec,
                                                  final MemorySegment weights,
                                                  final long offset,
                                                  final int size) {
        assert S_SPECIES_HALF.length() == F_SPECIES.length();
        FloatVector val = FloatVector.zero(F_SPECIES);
        int upperBound = F_SPECIES.loopBound(size);

        int i = 0;
        for (; i < upperBound; i += F_SPECIES.length()) {
            FloatVector vecVector = FloatVector.fromArray(F_SPECIES, vec, i);
            ShortVector wBits16 = ShortVector.fromMemorySegment(S_SPECIES_HALF, weights,
                    offset + (long) i * 2L, ByteOrder.LITTLE_ENDIAN);

            FloatVector wVector = wBits16
                    .castShape(I_SPECIES, 0) // (int) vi
                    .lanewise(VectorOperators.LSHL, 16) // vi <<= 16
                    .reinterpretAsFloats(); // Float.intBitsToFloat(vi)

            val = wVector.fma(vecVector, val);
        }

        float result = val.reduceLanes(VectorOperators.ADD);

        for (; i < size; i++) {
            result = scalarDot(vec, weights, offset, i, result);
        }

        return result;
    }

    @Deprecated
    private static float scalarDot(float[] vec, MemorySegment weights, long offset, int i, float result) {
        int bf16Int = weights.get(ValueLayout.JAVA_SHORT_UNALIGNED, offset + (long) i * 2L) & 0xFFFF;
        result += vec[i] * Float.intBitsToFloat(bf16Int << 16);
        return result;
    }

    /**
     * Multiply MXFP4 quantized expert weight matrix by input vector using vectorized operations.
     *
     * <p><strong>MXFP4 Format:</strong>
     * - Weights stored as 4-bit values (0-15) packed 2 per byte
     * - Each 32-element block has one shared scale factor
     * - Memory layout: 16 bytes per 32-element block (32 × 4-bit = 128 bits = 16 bytes)
     *
     * <p><strong>Memory Layout:</strong>
     * [Expert₀][Expert₁]...[Expertₙ] where each expert is [rows×cols] MXFP4 matrix
     *
     * <p><strong>Vectorization Strategy:</strong>
     * - Process 32 elements per iteration (one MXFP4 block)
     * - Use ByteVector.rearrange() for fast 4-bit unpacking via lookup table
     * - Dual accumulator pattern for better instruction-level parallelism
     * - Scalar fallback for remaining elements
     *
     * @param vec              input vector (float32, length == cols)
     * @param allExpertWeights MemorySegment storing MXFP4 packed weights for all experts
     * @param expertIdx        which expert to use
     * @param rows             number of rows in the expert matrix (output dim)
     * @param cols             number of cols in the expert matrix (input dim)
     * @param scales           Pre-scaled block-level scale factors (already multiplied by 0.1f)
     * @return Output vector of size rows
     */
    public static float[] matmulMXFP4ExpertVec(final float[] vec,
                                               final MemorySegment allExpertWeights,
                                               final int expertIdx,
                                               final int rows,
                                               final int cols,
                                               final float[] scales) {
        final float[] out = new float[rows];
        final int expertOffset = expertIdx * rows * cols;

        if (rows >= 32) {
            IntStream.range(0, rows).parallel().forEach(r -> {
                out[r] = vectorizedMXFP4DotProduct(vec, allExpertWeights, expertOffset + r * cols, cols, scales);
            });
        } else {
            for (int r = 0; r < rows; r++) {
                out[r] = vectorizedMXFP4DotProduct(vec, allExpertWeights, expertOffset + r * cols, cols, scales);
            }
        }
        return out;
    }

    private static float vectorizedMXFP4DotProduct(final float[] vec,
                                                   final MemorySegment allExpertWeights,
                                                   final int offset,
                                                   final int n,
                                                   final float[] blockLevelScales) {
        float acc;
        int i = 0;

        FloatVector acc1 = FloatVector.zero(F_SPECIES);
        FloatVector acc2 = FloatVector.zero(F_SPECIES);

        int groupSize = B_SPECIES.length() / F_SPECIES.length();
        int laneSize = F_SPECIES.length();

        for (; i + 32 <= n; i += 32) {
            int blockIdx = (offset + i) / 32;
            float scale = blockLevelScales[blockIdx];
            FloatVector scales = FloatVector.broadcast(F_SPECIES, scale);

            ByteVector weights = ByteVector.fromMemorySegment(B_SPECIES, allExpertWeights, (long) blockIdx * 16, ByteOrder.LITTLE_ENDIAN);
            ByteVector loNibbles = weights.and((byte) 0x0F);
            ByteVector hiNibbles = weights.lanewise(VectorOperators.LSHR, 4);

            ByteVector loWeights = MXFP4_BYTE_TABLE.rearrange(loNibbles.toShuffle());
            ByteVector hiWeights = MXFP4_BYTE_TABLE.rearrange(hiNibbles.toShuffle());

            for (int j = 0; j < groupSize; j++) {
                Vector<Float> vLoW = loWeights.convertShape(VectorOperators.B2F, F_SPECIES, j);
                Vector<Float> vHiW = hiWeights.convertShape(VectorOperators.B2F, F_SPECIES, j);

                FloatVector vLoVec = FloatVector.fromArray(F_SPECIES, vec, i + ((j * 2) * laneSize));
                FloatVector vHiVec = FloatVector.fromArray(F_SPECIES, vec, i + (((j * 2) + 1) * laneSize));

                acc1 = vLoW.reinterpretAsFloats().mul(scales).fma(vLoVec, acc1);
                acc2 = vHiW.reinterpretAsFloats().mul(scales).fma(vHiVec, acc2);
            }
        }

        acc = acc1.add(acc2).reduceLanes(VectorOperators.ADD);

        if (i < n) {
            acc = handleRemaining(vec, allExpertWeights, offset, n, blockLevelScales, i, acc);
        }

        return acc;
    }

    private static float handleRemaining(float[] vec, MemorySegment allExpertWeights, int offset, int n, float[] scales, int i, float acc) {
        while (i < n) {
            int blockIdx = (offset + i) / 32;
            int elemInBlock = (offset + i) % 32;
            float scale = scales[blockIdx];

            int byteIdx = elemInBlock / 2;
            int blockStart = blockIdx * 16;
            byte packed = allExpertWeights.get(ValueLayout.JAVA_BYTE, blockStart + byteIdx);

            int fp4Idx = (elemInBlock % 2 == 0) ? (packed & 0x0F) : ((packed >> 4) & 0x0F);
            float weight = MXFP4_BYTES[fp4Idx] * scale;
            acc += weight * vec[i];
            i++;
        }
        return acc;
    }
}