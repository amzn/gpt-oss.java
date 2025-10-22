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

            String[] args = {"/test/model.safetensors", "-m", "generate", "-p", "Hello world", "-n", "10", "-t", "0.5"};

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

            String[] args = {"/test/model.safetensors", "-m", "chat"};

            GPTOSSCli.main(args);

            assertEquals(1, mockedInference.constructed().size());
            ModelInference mockEngine = mockedInference.constructed().get(0);

            verify(mockEngine).generate(eq("Hello"), eq(100), eq(0.1f), any(int[].class), eq(false));
            verify(mockEngine).close();
        }
    }

    @Test
    void testDebugMode() {
        try (MockedStatic<ModelBinLoader> mockedLoader = mockStatic(ModelBinLoader.class);
             MockedConstruction<ModelInference> mockedInference = mockConstruction(ModelInference.class)) {

            TransformerWeights mockWeights = createMockWeights();
            mockedLoader.when(() -> ModelBinLoader.loadModelBin(any(String.class), any(GPTConfig.class)))
                    .thenReturn(mockWeights);

            String[] args = {"/test/model.safetensors", "-m", "generate", "-p", "Test", "--debug"};

            GPTOSSCli.main(args);

            ModelInference mockEngine = mockedInference.constructed().get(0);
            verify(mockEngine).setDebug(true);
        }
    }

    @Test
    void testCustomStopTokens() {
        try (MockedStatic<ModelBinLoader> mockedLoader = mockStatic(ModelBinLoader.class);
             MockedConstruction<ModelInference> mockedInference = mockConstruction(ModelInference.class)) {

            TransformerWeights mockWeights = createMockWeights();
            mockedLoader.when(() -> ModelBinLoader.loadModelBin(any(String.class), any(GPTConfig.class)))
                    .thenReturn(mockWeights);

            String[] args = {"/test/model.safetensors", "-m", "generate", "-p", "Test", "-s", "1,2,3"};

            GPTOSSCli.main(args);

            ModelInference mockEngine = mockedInference.constructed().get(0);
            verify(mockEngine).generate(eq("Test"), eq(100), eq(0.1f), eq(new int[]{1, 2, 3}), eq(false));
        }
    }

    @Test
    void testModel120B() {
        try (MockedStatic<ModelBinLoader> mockedLoader = mockStatic(ModelBinLoader.class);
             MockedConstruction<ModelInference> mockedInference = mockConstruction(ModelInference.class)) {

            TransformerWeights mockWeights = createMockWeights();
            mockedLoader.when(() -> ModelBinLoader.loadModelBin(any(String.class), any(GPTConfig.class)))
                    .thenReturn(mockWeights);

            String[] args = {"/test/model.safetensors", "-m", "generate", "-p", "Test", "--model-size", "20b"};

            GPTOSSCli.main(args);

            assertEquals(1, mockedInference.constructed().size());
        }
    }

    @Test
    void testMultiTurnChat() {
        String input = "Hello\nHow are you?\nquit\n";
        System.setIn(new ByteArrayInputStream(input.getBytes()));

        try (MockedStatic<ModelBinLoader> mockedLoader = mockStatic(ModelBinLoader.class);
             MockedConstruction<ModelInference> mockedInference = mockConstruction(ModelInference.class)) {

            TransformerWeights mockWeights = createMockWeights();
            mockedLoader.when(() -> ModelBinLoader.loadModelBin(any(String.class), any(GPTConfig.class)))
                    .thenReturn(mockWeights);

            String[] args = {"/test/model.safetensors", "-m", "chat", "--multi-turn"};

            GPTOSSCli.main(args);

            ModelInference mockEngine = mockedInference.constructed().get(0);
            verify(mockEngine, atLeast(2)).generate(any(String.class), eq(100), eq(0.1f), any(int[].class), eq(true));
        }
    }

    @Test
    void testAllParametersCombined() {
        try (MockedStatic<ModelBinLoader> mockedLoader = mockStatic(ModelBinLoader.class);
             MockedConstruction<ModelInference> mockedInference = mockConstruction(ModelInference.class)) {

            TransformerWeights mockWeights = createMockWeights();
            mockedLoader.when(() -> ModelBinLoader.loadModelBin(any(String.class), any(GPTConfig.class)))
                    .thenReturn(mockWeights);

            String[] args = {
                    "/test/model.safetensors",
                    "-m", "generate",
                    "-p", "Complex test prompt",
                    "-n", "256",
                    "-t", "0.8",
                    "-s", "100,200,300",
                    "--debug",
                    "--model-size", "20b"
            };

            GPTOSSCli.main(args);

            ModelInference mockEngine = mockedInference.constructed().get(0);
            verify(mockEngine).setDebug(true);
            verify(mockEngine).generate(eq("Complex test prompt"), eq(256), eq(0.8f), eq(new int[]{100, 200, 300}), eq(false));
        }
    }

    private TransformerWeights createMockWeights() {
        return mock(TransformerWeights.class);
    }
}