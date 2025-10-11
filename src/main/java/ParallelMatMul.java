import jdk.incubator.vector.*;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.stream.IntStream;

/**
 * Parallel matrix multiplication using vectorized operations
 */
public class ParallelMatMul {

    private static final VectorSpecies<Float> F_SPECIES = FloatVector.SPECIES_PREFERRED;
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
}