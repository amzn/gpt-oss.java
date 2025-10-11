import jdk.incubator.vector.*;

public class MXFP4Test {

    private static final VectorSpecies<Byte> BYTE_SPECIES = ByteVector.SPECIES_128;
    private static final VectorSpecies<Float> FLOAT_SPECIES = FloatVector.SPECIES_128;
    private static final VectorSpecies<Integer> INT_SPECIES = IntVector.SPECIES_128;

    public static void main(String[] args) {
//        test1();
        test2();
//        test3();
    }

    static void test3() {
        // Input: float vector with indices 0-15
        float[] inputIndices = {2.0f, 5.0f, 8.0f, 12.0f};
        FloatVector indexVector = FloatVector.fromArray(FLOAT_SPECIES, inputIndices, 0);

        // Lookup table with 16 float values
        int[] lut = {
                1, 2, 4, 8, // 0-3
                16, 32, 64, 128, // 4-7
                256, 512, 1024, 2048, // 8-11
                4096, 8192, 16384, 32768// 12-15
        };

        // Convert float indices to integers and perform lookup
        IntVector result = performLookupFixed(indexVector, lut);

        System.out.println("Input indices: " + arrayToString(inputIndices));
        System.out.println("Lookup result: " + vectorToString(result));

        // Verify: should be [4.0, 32.0, 256.0, 4096.0]
    }

    public static IntVector performLookup(FloatVector indexVector, int[] lut) {
        // Step 1: Convert float indices to integers
        Vector<Integer> intIndices = indexVector.convert(VectorOperators.F2I, 0);

        // Step 2: Load LUT into a vector (we need to handle 16 elements with appropriate species)
        // FloatVector lutVector = FloatVector.fromArray(FloatVector.SPECIES_128, lut, 0);
        IntVector lutVector = IntVector.fromArray(IntVector.SPECIES_128, lut, 0);

        // Step 3: Create shuffle from integer indices
        VectorShuffle<Integer> shuffle = intIndices.toShuffle();

        // Step 4: Rearrange LUT vector using the shuffle
        return lutVector.rearrange(shuffle);
    }

    public static IntVector performLookupFixed(FloatVector indexVector, int[] lut) {
        // Step 1: Convert float indices to integers
        IntVector intIndices = (IntVector) indexVector.convert(VectorOperators.F2I, 0);

        System.out.println("Converted int indices: " + vectorToString(intIndices));

        // Step 2: We need to use gather since our LUT has more elements than vector lanes
        // Create index array for gather operation
        int[] indexArray = new int[intIndices.length()];
        intIndices.intoArray(indexArray, 0);

        // Step 3: Use gather to lookup values from the full LUT
        return IntVector.fromArray(INT_SPECIES, lut, 0, indexArray, 0);
    }

    static void test1() {
        // Input: ByteVector with 16 byte indices (0-15)
        byte[] byteIndices = {0x01, 0x02, 0x03, 0x04, 0x08, 0x07, 0x06, 0x05, 0, 4, 9, 11, 6, 10, 13, 15};
        ByteVector indexVector = ByteVector.fromArray(BYTE_SPECIES, byteIndices, 0);

        // 16-entry LUT with float values
        float[] lut = {
                1.0f, 2.0f, 4.0f, 8.0f, // 0-3
                16.0f, 32.0f, 64.0f, 128.0f, // 4-7
                256.0f, 512.0f, 1024.0f, 2048.0f, // 8-11
                4096.0f, 8192.0f, 16384.0f, 32768.0f // 12-15
        };

        // Perform the lookup
        FloatVector result = performByteLookup(indexVector, lut);

        System.out.println("Byte indices: " + byteArrayToString(byteIndices));
        System.out.println("Lookup result: " + vectorToString(result));
    }

    static void test2() {
        // Input byte indices
        byte[] byteIndices = {15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0};
        ByteVector indexVector = ByteVector.fromArray(BYTE_SPECIES, byteIndices, 0);

        // 16-entry LUT
        float[] lut = new float[16];
        for (int i = 0; i < 16; i++) {
            lut[i] = (float) Math.sin(i * 0.1); // Example: sine values
        }

        FloatVector result = lookupWith512Species(indexVector, lut);
        System.out.println("Reversed indices: " + byteArrayToString(byteIndices));
        System.out.println("Sine lookup result: " + vectorToString(result));
    }

    public static FloatVector lookupWith512Species(ByteVector indexVector, float[] lut) {
        // Convert byte to int with zero extension
        Vector<Integer> intIndices = indexVector.convert(VectorOperators.B2I, 0);

        // Load entire 16-element LUT into 512-bit vector (16 floats)
        FloatVector lutVector = FloatVector.fromArray(FLOAT_SPECIES, lut, 0);

        // Create shuffle for 16 lanes
        // VectorShuffle<Float> shuffle = intIndices.reinterpretAsFloats().toShuffle();
        // Step 3: Convert int indices to shuffle - THIS IS THE TRICKY PART
        // We need to ensure the indices are valid for 16 lanes (0-15)
        VectorShuffle<Float> shuffle = VectorShuffle.fromValues(
                FloatVector.SPECIES_128,
                intIndices.toIntArray()  // This creates the intermediate array we wanted to avoid
        );

        return lutVector.rearrange(shuffle);
    }

    public static FloatVector performByteLookup(ByteVector indexVector, float[] lut) {
        // Step 1: Convert byte indices to integer indices
        Vector<Integer> intIndices = indexVector.convert(VectorOperators.B2I, 0);

        // Step 2: Load LUT into appropriate vector format
        // We need to handle 16 elements, so we might need multiple 128-bit vectors
        // or use a larger species if available
        FloatVector lutVector = FloatVector.fromArray(FloatVector.SPECIES_128, lut, 0);

        // Step 3: Create shuffle and rearrange
        VectorShuffle<Float> shuffle = intIndices.reinterpretAsFloats().toShuffle();
        return lutVector.rearrange(shuffle);
    }

    private static String byteArrayToString(byte[] array) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < array.length; i++) {
            sb.append(array[i] & 0xFF); // Convert to unsigned for display
            if (i < array.length - 1) sb.append(", ");
        }
        sb.append("]");
        return sb.toString();
    }

    private static String vectorToString(FloatVector vec) {
        float[] array = new float[vec.species().length()];
        vec.intoArray(array, 0);
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < array.length; i++) {
            sb.append(String.format("%.1f", array[i]));
            if (i < array.length - 1) sb.append(", ");
        }
        sb.append("]");
        return sb.toString();
    }

    private static String vectorToString(IntVector vec) {
        int[] array = new int[vec.species().length()];
        vec.intoArray(array, 0);
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < array.length; i++) {
            sb.append(String.format("%d", array[i]));
            if (i < array.length - 1) sb.append(", ");
        }
        sb.append("]");
        return sb.toString();
    }

    private static String arrayToString(float[] array) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < array.length; i++) {
            sb.append(String.format("%.1f", array[i]));
            if (i < array.length - 1) sb.append(", ");
        }
        sb.append("]");
        return sb.toString();
    }
}
