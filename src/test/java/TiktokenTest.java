import com.knuddels.jtokkit.Encodings;
import com.knuddels.jtokkit.api.Encoding;
import com.knuddels.jtokkit.api.EncodingRegistry;
import com.knuddels.jtokkit.api.EncodingType;
import com.knuddels.jtokkit.api.IntArrayList;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

public class TiktokenTest {

    @Test
    public void testBasicEncodingDecoding() {
        EncodingRegistry registry = Encodings.newDefaultEncodingRegistry();
        Encoding enc = registry.getEncoding(EncodingType.O200K_BASE);
        
        String[] testCases = {
            "Hello, world!",
            "The quick brown fox jumps over the lazy dog.",
            "Artificial intelligence is transforming technology.",
            "Java is a powerful programming language for enterprise applications.",
            "Machine learning models require large datasets for training."
        };
        
        for (String text : testCases) {
            IntArrayList encoded = enc.encode(text);
            String decoded = enc.decode(encoded);
            
            assertEquals(text, decoded, "Decoded text should match original");
            assertTrue(encoded.size() > 0, "Encoded tokens should not be empty");
            
            System.out.printf("Text: '%s' -> Tokens: %d -> %s%n", 
                text, encoded.size(), encoded.toString());
        }
    }

    // https://tiktokenizer.vercel.app/?model=o200k_base
    @Test
    public void testChatTemplate() {
        EncodingRegistry registry = Encodings.newDefaultEncodingRegistry();
        Encoding enc = registry.getEncoding(EncodingType.O200K_BASE);
        
        String chatInput = "<|im_start|>system<|im_sep|>You are a helpful assistant<|im_end|>" +
                "<|im_start|>user<|im_sep|><|im_end|><|im_start|>assistant<|im_sep|>";
        IntArrayList encoded = enc.encode(chatInput);
        
        int[] expectedTokens =
                {27, 91, 321, 10949, 91, 29, 17360, 27, 91, 321, 145582, 91, 29, 3575, 553, 261, 10297, 29186, 27, 91,
                        321, 13707, 91, 3784, 91, 321, 10949, 91, 29, 1428, 27, 91, 321, 145582, 91, 3784, 91, 321,
                        13707, 91, 3784, 91, 321, 10949, 91, 29, 173781, 27, 91, 321, 145582, 91, 29};
        
        assertEquals(expectedTokens.length, encoded.size(), "Token count should match expected");
        
        for (int i = 0; i < expectedTokens.length; i++) {
            assertEquals(expectedTokens[i], encoded.get(i), "Token at position " + i + " should match");
        }
        
        String decoded = enc.decode(encoded);
        assertEquals(chatInput, decoded, "Decoded text should match original chat template");
        
        System.out.printf("Chat template: '%s'%n", chatInput);
        System.out.printf("Encoded tokens: %s%n", encoded.toString());
    }
    
    @Test
    public void testSpecialCharacters() {
        EncodingRegistry registry = Encodings.newDefaultEncodingRegistry();
        Encoding enc = registry.getEncoding(EncodingType.O200K_BASE);
        
        String text = "Special chars: @#$%^&*()_+-=[]{}|;':\",./<>?";
        IntArrayList encoded = enc.encode(text);
        String decoded = enc.decode(encoded);
        
        assertEquals(text, decoded);
        System.out.printf("Special chars encoded to %d tokens%n", encoded.size());
    }
    
    @Test
    public void testMultilingualText() {
        EncodingRegistry registry = Encodings.newDefaultEncodingRegistry();
        Encoding enc = registry.getEncoding(EncodingType.O200K_BASE);
        
        String[] multilingualTexts = {
            "Hello 世界 مرحبا",
            "Bonjour le monde",
            "Hola mundo",
            "こんにちは世界"
        };
        
        for (String text : multilingualTexts) {
            IntArrayList encoded = enc.encode(text);
            String decoded = enc.decode(encoded);
            
            assertEquals(text, decoded);
            System.out.printf("'%s' -> %d tokens%n", text, encoded.size());
        }
    }
}