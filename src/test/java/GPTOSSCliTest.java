import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.mockito.MockedConstruction;
import org.mockito.MockedStatic;
import org.mockito.junit.jupiter.MockitoExtension;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.io.PrintStream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.*;

@ExtendWith(MockitoExtension.class)
class GPTOSSCliTest {

    private ByteArrayOutputStream outputStream;
    private ByteArrayOutputStream errorStream;
    private PrintStream originalOut;
    private PrintStream originalErr;
    private InputStream originalIn;

    @BeforeEach
    void setUp() {
        outputStream = new ByteArrayOutputStream();
        errorStream = new ByteArrayOutputStream();
        originalOut = System.out;
        originalErr = System.err;
        originalIn = System.in;

        System.setOut(new PrintStream(outputStream));
        System.setErr(new PrintStream(errorStream));
    }

    @AfterEach
    void tearDown() {
        System.setOut(originalOut);
        System.setErr(originalErr);
        System.setIn(originalIn);
    }

    @Test
    void testGenerateMode() {
        try (MockedStatic<ModelBinLoader> mockedLoader = mockStatic(ModelBinLoader.class);
             MockedConstruction<ModelInference> mockedInference = mockConstruction(ModelInference.class)) {

            TransformerWeights mockWeights = createMockWeights();
            mockedLoader.when(() -> ModelBinLoader.loadModelBin(any(String.class), any(GPTConfig.class)))
                    .thenReturn(mockWeights);

            String[] args = {"/test/model.bin", "-m", "generate", "-p", "Hello world", "-n", "10", "-t", "0.5"};

            GPTOSSCli.main(args);

            assertEquals(1, mockedInference.constructed().size());
            ModelInference mockEngine = mockedInference.constructed().get(0);

            verify(mockEngine).setDebug(false);
            verify(mockEngine).generate(eq("Hello world"), eq(10), eq(0.5f), any(int[].class), eq(false));
            verify(mockEngine).close();
        }
    }

    @Test
    void testChatModeWithQuit() {
        String input = "Hello\nquit\n";
        System.setIn(new ByteArrayInputStream(input.getBytes()));

        try (MockedStatic<ModelBinLoader> mockedLoader = mockStatic(ModelBinLoader.class);
             MockedConstruction<ModelInference> mockedInference = mockConstruction(ModelInference.class)) {

            TransformerWeights mockWeights = createMockWeights();
            mockedLoader.when(() -> ModelBinLoader.loadModelBin(any(String.class), any(GPTConfig.class)))
                    .thenReturn(mockWeights);

            String[] args = {"/test/model.bin", "-m", "chat"};

            GPTOSSCli.main(args);

            assertEquals(1, mockedInference.constructed().size());
            ModelInference mockEngine = mockedInference.constructed().get(0);

            verify(mockEngine).generate(eq("Hello"), eq(100), eq(0.1f), any(int[].class), eq(false));
            verify(mockEngine).close();
        }
    }

    private TransformerWeights createMockWeights() {
        TransformerWeights weights = new TransformerWeights();
        
        java.lang.foreign.Arena arena = java.lang.foreign.Arena.ofConfined();
        weights.arena = arena;

        // set small for test only
        int vocabSize = 100;
        int hiddenSize = 128;
        int embeddingSize = vocabSize * hiddenSize;

        weights.embeddingWeight = new float[embeddingSize];
        weights.unembeddingWeight = new float[embeddingSize];
        weights.normScale = new float[hiddenSize];

        for (int i = 0; i < embeddingSize; i++) {
            weights.embeddingWeight[i] = 1.0f;
            weights.unembeddingWeight[i] = 1.0f;
        }

        for (int i = 0; i < hiddenSize; i++) {
            weights.normScale[i] = 1.0f;
        }

        return weights;
    }
}