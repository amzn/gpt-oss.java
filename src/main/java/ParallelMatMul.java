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
    private static final VectorSpecies<Float> F_SPECIES = FloatVector.SPECIES_256;
    private static final VectorSpecies<Short> S_SPECIES_HALF = VectorShape.forBitSize(F_SPECIES.vectorBitSize() / 2).withLanes(short.class);
    private static final VectorSpecies<Integer> I_SPECIES = IntVector.SPECIES_PREFERRED;

    private static final boolean VECTORIZED_MATMUL_ENABLED = true;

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
            if (VECTORIZED_MATMUL_ENABLED) {
                result[i] = vectorizedMatmul(w, x, i * n, n);
            } else {
                float val = 0.0f;
                for (int j = 0; j < n; j++) {
                    val += w[i * n + j] * x[j];
                }
                result[i] = val;
            }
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
                FloatVector va = FloatVector.fromArray(F_SPECIES, a, aOffset + i);
                FloatVector vb = FloatVector.fromArray(F_SPECIES, b, i);
                acc1 = acc1.add(va.mul(vb));

                FloatVector vc = FloatVector.fromArray(F_SPECIES, a, aOffset + i + F_SPECIES.length());
                FloatVector vd = FloatVector.fromArray(F_SPECIES, b, i + F_SPECIES.length());
                acc2 = acc2.add(vc.mul(vd));

                FloatVector ve = FloatVector.fromArray(F_SPECIES, a, aOffset + i + 2 * F_SPECIES.length());
                FloatVector vf = FloatVector.fromArray(F_SPECIES, b, i + 2 * F_SPECIES.length());
                acc3 = acc3.add(ve.mul(vf));

                FloatVector vg = FloatVector.fromArray(F_SPECIES, a, aOffset + i + 3 * F_SPECIES.length());
                FloatVector vh = FloatVector.fromArray(F_SPECIES, b, i + 3 * F_SPECIES.length());
                acc4 = acc4.add(vg.mul(vh));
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

    private static float scalarDot(float[] vec, MemorySegment weights, long offset, int i, float result) {
        int bf16Int = weights.get(ValueLayout.JAVA_SHORT_UNALIGNED, offset + (long) i * 2L) & 0xFFFF;
        result += vec[i] * Float.intBitsToFloat(bf16Int << 16);
        return result;
    }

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

    /**
     * SIMD-optimized dot product with on-the-fly MXFP4 dequantization
     */
    private static float vectorizedMXFP4DotProduct(final float[] vec,
                                                   final MemorySegment allExpertWeights,
                                                   final int offset,
                                                   final int n,
                                                   final float[] scales) {
        float acc = 0.0f;
        int i = 0;

        FloatVector accV = FloatVector.zero(F_SPECIES);
        float[] weights = new float[F_SPECIES.length()];

        // ---------- The below code is experimental to use MXFP4 precision weights for projection !!! -----------
        // Process in blocks of 32 elements (16 bytes = 32 FP4 values)
        // Take 256-bit lane sized vector for instance which means we can process 8 floats in instruction-parallel way
        // To build a JAR, skip test cases, just run ./gradlew shadowJar
        while (i + 32 <= n) {
            int blockIdx = (offset + i) / 32;
            float scale = scales[blockIdx];
            FloatVector vScales = FloatVector.broadcast(F_SPECIES, scale);

            ByteVector wBytes = ByteVector.fromMemorySegment(B_SPECIES, allExpertWeights, blockIdx * 16, ByteOrder.LITTLE_ENDIAN);
            ByteVector loNibbles = wBytes.and((byte) 0x0F);
            ByteVector hiNibbles = wBytes.lanewise(VectorOperators.LSHR, 4).and((byte) 0x0F);

            for (int bytePair = 0; bytePair < 4; bytePair++) {
                int byte1 = bytePair * 4;
                int byte2 = bytePair * 4 + 1;
                int byte3 = bytePair * 4 + 2;
                int byte4 = bytePair * 4 + 3;

                // :( this is where we can not do parallel execution unless it is 512-bit lane size
                weights[0] = MXFP4_VALUES[loNibbles.lane(byte1) & 0x0F];
                weights[1] = MXFP4_VALUES[hiNibbles.lane(byte1) & 0x0F];
                weights[2] = MXFP4_VALUES[loNibbles.lane(byte2) & 0x0F];
                weights[3] = MXFP4_VALUES[hiNibbles.lane(byte2) & 0x0F];

                weights[4] = MXFP4_VALUES[loNibbles.lane(byte3) & 0x0F];
                weights[5] = MXFP4_VALUES[hiNibbles.lane(byte3) & 0x0F];
                weights[6] = MXFP4_VALUES[loNibbles.lane(byte4) & 0x0F];
                weights[7] = MXFP4_VALUES[hiNibbles.lane(byte4) & 0x0F];

                FloatVector wv = FloatVector.fromArray(F_SPECIES, weights, 0);
                int vecPos = i + (bytePair * 8);
                FloatVector xv = FloatVector.fromArray(F_SPECIES, vec, vecPos);

                accV = wv.mul(vScales).fma(xv, accV);
            }

            i += 32;
        }

        acc = accV.reduceLanes(VectorOperators.ADD);

        // Handle remaining elements
        while (i < n) {
            int blockIdx = (offset + i) / 32;
            int elemInBlock = (offset + i) % 32;
            float scale = scales[blockIdx];

            int byteIdx = elemInBlock / 2;
            int blockStart = blockIdx * 16;
            byte packed = allExpertWeights.get(ValueLayout.JAVA_BYTE, blockStart + byteIdx);

            int fp4Idx = (elemInBlock % 2 == 0) ? (packed & 0x0F) : ((packed >> 4) & 0x0F);
            float weight = MXFP4_VALUES[fp4Idx] * scale;
            acc += weight * vec[i];
            i++;
        }

        return acc;
    }

    private static final float[] MXFP4_VALUES = {
            +0.0f, +0.5f, +1.0f, +1.5f, +2.0f, +3.0f, +4.0f, +6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
}