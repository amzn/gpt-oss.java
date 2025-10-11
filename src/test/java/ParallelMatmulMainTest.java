import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

public class ParallelMatmulMainTest {
    
    private static final VectorSpecies<Float> PREF_FLOAT_SPECIES = FloatVector.SPECIES_PREFERRED;

    public static void main(String[] args) {
        int size = 20000;
        float[] a = new float[size];
        float[] b = new float[size];
        
        // Initialize with random values
        for (int i = 0; i < size; i++) {
            a[i] = (float) Math.random();
            b[i] = (float) Math.random();
        }
        
        // Warmup
        for (int i = 0; i < 20000; i++) {
            vectorizedFmaMatmul(a, b, 0, size);
            vectorizedMatmul(a, b, 0, size);
        }
        
        // Benchmark FMA approach
        long start = System.nanoTime();
        float result1 = 0;
        for (int i = 0; i < 200000; i++) {
            result1 = vectorizedFmaMatmul(a, b, 0, size);
        }
        long fmaTime = System.nanoTime() - start;
        
        // Benchmark regular approach
        start = System.nanoTime();
        float result2 = 0;
        for (int i = 0; i < 200000; i++) {
            result2 = vectorizedMatmul(a, b, 0, size);
        }
        long regularTime = System.nanoTime() - start;

        start = System.nanoTime();
        float result3 = 0;
        for (int i = 0; i < 200000; i++) {
            result3 = vectorizedMatmul2(a, b, 0, size);
        }
        long regularTime2 = System.nanoTime() - start;
        
        System.out.printf("FMA approach: %.2f ms (result: %.6f)\n", fmaTime / 1_000_000.0, result1);
        System.out.printf("Regular approach: %.2f ms (result: %.6f)\n", regularTime / 1_000_000.0, result2);
        System.out.printf("Regular approach 2: %.2f ms (result: %.6f)\n", regularTime2 / 1_000_000.0, result3);
        System.out.printf("Speedup: %.2fx\n", (double) regularTime / fmaTime);
    }

    static float vectorizedMatmul2(float[] a, float[] b, int aOffset, int bound) {
        int i = 0;
        float res = 0.0F;

        // Check if we have enough elements for vectorization
        if (bound >= PREF_FLOAT_SPECIES.length()) {
            // vector loop is unrolled 4x (4 accumulators in parallel)
            FloatVector acc1 = FloatVector.zero(PREF_FLOAT_SPECIES);
            FloatVector acc2 = FloatVector.zero(PREF_FLOAT_SPECIES);
            FloatVector acc3 = FloatVector.zero(PREF_FLOAT_SPECIES);
            FloatVector acc4 = FloatVector.zero(PREF_FLOAT_SPECIES);

            int vectorLen = PREF_FLOAT_SPECIES.length();
            int maxSafeElements = Math.min(bound, Math.min(a.length - aOffset, b.length));
            int upperBound = maxSafeElements - (4 * vectorLen - 1);

            for (; i < upperBound; i += 4 * vectorLen) {
                FloatVector va = FloatVector.fromArray(PREF_FLOAT_SPECIES, a, aOffset + i);
                FloatVector vb = FloatVector.fromArray(PREF_FLOAT_SPECIES, b, i);
                acc1 = acc1.add(va.mul(vb));

                FloatVector vc = FloatVector.fromArray(PREF_FLOAT_SPECIES, a, aOffset + i + vectorLen);
                FloatVector vd = FloatVector.fromArray(PREF_FLOAT_SPECIES, b, i + vectorLen);
                acc2 = acc2.add(vc.mul(vd));

                FloatVector ve = FloatVector.fromArray(PREF_FLOAT_SPECIES, a, aOffset + i + 2 * vectorLen);
                FloatVector vf = FloatVector.fromArray(PREF_FLOAT_SPECIES, b, i + 2 * vectorLen);
                acc3 = acc3.add(ve.mul(vf));

                FloatVector vg = FloatVector.fromArray(PREF_FLOAT_SPECIES, a, aOffset + i + 3 * vectorLen);
                FloatVector vh = FloatVector.fromArray(PREF_FLOAT_SPECIES, b, i + 3 * vectorLen);
                acc4 = acc4.add(vg.mul(vh));
            }

            // reduce
            FloatVector res1 = acc1.add(acc2);
            FloatVector res2 = acc3.add(acc4);
            res += res1.add(res2).reduceLanes(VectorOperators.ADD);
        }

        // Handle remaining elements
        for (; i < bound; i++) {
            res += a[aOffset + i] * b[i];
        }
        return res;
    }

    static float vectorizedFmaMatmul(float[] a, float[] b, int aOffset, int bound) {
        int i = 0;
        float res = 0.0F;

        // Check if we have enough elements for vectorization
        if (bound >= PREF_FLOAT_SPECIES.length()) {
            // vector loop is unrolled 4x (4 accumulators in parallel)
            FloatVector acc1 = FloatVector.zero(PREF_FLOAT_SPECIES);
            FloatVector acc2 = FloatVector.zero(PREF_FLOAT_SPECIES);
            FloatVector acc3 = FloatVector.zero(PREF_FLOAT_SPECIES);
            FloatVector acc4 = FloatVector.zero(PREF_FLOAT_SPECIES);

            int upperBound = PREF_FLOAT_SPECIES.loopBound(bound - 4 * PREF_FLOAT_SPECIES.length());
            for (; i <= upperBound; i += 4 * PREF_FLOAT_SPECIES.length()) {
                if (aOffset + i + 4 * PREF_FLOAT_SPECIES.length() <= a.length &&
                        i + 4 * PREF_FLOAT_SPECIES.length() <= b.length) {

                    FloatVector va = FloatVector.fromArray(PREF_FLOAT_SPECIES, a, aOffset + i);
                    FloatVector vb = FloatVector.fromArray(PREF_FLOAT_SPECIES, b, i);
                    acc1 = va.fma(vb, acc1);

                    FloatVector vc = FloatVector.fromArray(PREF_FLOAT_SPECIES, a, aOffset + i + PREF_FLOAT_SPECIES.length());
                    FloatVector vd = FloatVector.fromArray(PREF_FLOAT_SPECIES, b, i + PREF_FLOAT_SPECIES.length());
                    acc2 = vc.fma(vd, acc2);

                    FloatVector ve = FloatVector.fromArray(PREF_FLOAT_SPECIES, a, aOffset + i + 2 * PREF_FLOAT_SPECIES.length());
                    FloatVector vf = FloatVector.fromArray(PREF_FLOAT_SPECIES, b, i + 2 * PREF_FLOAT_SPECIES.length());
                    acc3 = ve.fma(vf, acc3);

                    FloatVector vg = FloatVector.fromArray(PREF_FLOAT_SPECIES, a, aOffset + i + 3 * PREF_FLOAT_SPECIES.length());
                    FloatVector vh = FloatVector.fromArray(PREF_FLOAT_SPECIES, b, i + 3 * PREF_FLOAT_SPECIES.length());
                    acc4 = vg.fma(vh, acc4);
                } else {
                    break;
                }
            }

            // reduce
            FloatVector res1 = acc1.add(acc2);
            FloatVector res2 = acc3.add(acc4);
            res += res1.add(res2).reduceLanes(VectorOperators.ADD);
        }

        // Handle remaining elements
        for (; i < bound; i++) {
            res += a[aOffset + i] * b[i];
        }
        return res;
    }


    static float vectorizedMatmul(float[] a, float[] b, int aOffset, int bound) {
        int i = 0;
        float res = 0.0F;

        // Check if we have enough elements for vectorization
        if (bound >= PREF_FLOAT_SPECIES.length()) {
            // vector loop is unrolled 4x (4 accumulators in parallel)
            FloatVector acc1 = FloatVector.zero(PREF_FLOAT_SPECIES);
            FloatVector acc2 = FloatVector.zero(PREF_FLOAT_SPECIES);
            FloatVector acc3 = FloatVector.zero(PREF_FLOAT_SPECIES);
            FloatVector acc4 = FloatVector.zero(PREF_FLOAT_SPECIES);

            int upperBound = PREF_FLOAT_SPECIES.loopBound(bound - 4 * PREF_FLOAT_SPECIES.length());
            for (; i <= upperBound; i += 4 * PREF_FLOAT_SPECIES.length()) {
                if (aOffset + i + 4 * PREF_FLOAT_SPECIES.length() <= a.length &&
                        i + 4 * PREF_FLOAT_SPECIES.length() <= b.length) {

                    FloatVector va = FloatVector.fromArray(PREF_FLOAT_SPECIES, a, aOffset + i);
                    FloatVector vb = FloatVector.fromArray(PREF_FLOAT_SPECIES, b, i);
                    acc1 = acc1.add(va.mul(vb));

                    FloatVector vc = FloatVector.fromArray(PREF_FLOAT_SPECIES, a, aOffset + i + PREF_FLOAT_SPECIES.length());
                    FloatVector vd = FloatVector.fromArray(PREF_FLOAT_SPECIES, b, i + PREF_FLOAT_SPECIES.length());
                    acc2 = acc2.add(vc.mul(vd));

                    FloatVector ve = FloatVector.fromArray(PREF_FLOAT_SPECIES, a, aOffset + i + 2 * PREF_FLOAT_SPECIES.length());
                    FloatVector vf = FloatVector.fromArray(PREF_FLOAT_SPECIES, b, i + 2 * PREF_FLOAT_SPECIES.length());
                    acc3 = acc3.add(ve.mul(vf));

                    FloatVector vg = FloatVector.fromArray(PREF_FLOAT_SPECIES, a, aOffset + i + 3 * PREF_FLOAT_SPECIES.length());
                    FloatVector vh = FloatVector.fromArray(PREF_FLOAT_SPECIES, b, i + 3 * PREF_FLOAT_SPECIES.length());
                    acc4 = acc4.add(vg.mul(vh));
                } else {
                    break;
                }
            }

            // reduce
            FloatVector res1 = acc1.add(acc2);
            FloatVector res2 = acc3.add(acc4);
            res += res1.add(res2).reduceLanes(VectorOperators.ADD);
        }

        // Handle remaining elements
        for (; i < bound; i++) {
            res += a[aOffset + i] * b[i];
        }
        return res;
    }
}