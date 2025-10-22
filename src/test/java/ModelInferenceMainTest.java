public class ModelInferenceMainTest {

    public static void main(String[] args) {
        String modelPath = "/Users/zhangxuv/temp/inference/gpt-oss-20b/original/model.safetensors";
        // Common Sense
        // String testPrompt = "The capital of France is";
        String testPrompt = "Why do people use umbrellas when it rains?";
        // String testPrompt = "What happens if you put ice in hot water?";
        // String testPrompt = "Name three things you might find in a kitchen";
        // String testPrompt = "Who was the 16th President of the United States?";
        // String testPrompt = "Explain the concept of rotary positional embeddings in transformers.";
        // String testPrompt = "What are the main differences between DynamoDB and PostgreSQL?";

        // Code & Programming
        // String testPrompt = "Write a Python function to reverse a linked list.";
        // String testPrompt = "Find the bug in this code snippet: int divide(int a, int b) { return a / b;}";
        // String testPrompt = "Explain how qkv = x @ Wqkv works in a transformer attention layer (matrix multiplication).";

        // Math & Calculation / Reasoning & Logic
        // String testPrompt = "What is 15% of 80?";
        // String testPrompt = "If a train travels 60 mph for 2.5 hours, how far does it go?";
        // String testPrompt = "Solve: 3x + 7 = 22";
        // String testPrompt = "Solve: 238 × 47 step by step.";
        // String testPrompt = "Logic puzzle: “A man has 3 hats (2 black, 1 white) and 3 people each wear one at random. What is the probability the first person sees at least one black hat?”";
        // String testPrompt = "If all cats are animals and some animals are pets, can we conclude that some cats are pets? Explain.";
        // String testPrompt = "Solve: If a train leaves city A at 9 AM at 60 km/h and another leaves city B at 10 AM at 80 km/h, when will they meet if the cities are 300 km apart?";
        // String testPrompt = "Analogy: “Apple is to Fruit as Carrot is to ___?”";

        // Creative Tasks
        // String testPrompt = "Write a haiku about technology";
        // String testPrompt = "Create a short product description for a wireless mouse";
        // String testPrompt = "Suggest three names for a pet cat";
        // String testPrompt = "Generate a 4-line poem about autumn in a futuristic city.";
        // String testPrompt = "Suggest three novel ways to reduce last-mile delivery costs in e-commerce.";
        // String testPrompt = "Design a small-scale distributed system for real-time stock trading.";
        // String testPrompt = "The sun rose over the abandoned city, and as I walked through the streets…";
        // String testPrompt = "Despite the heavy rain, the soccer match continued.";
        // String testPrompt = "He don’t know nothing about the project yet.";

        // Instruction Following
        // String testPrompt = "List exactly 5 European countries, numbered 1-5, with no additional text";
        // String testPrompt = "Respond with only 'YES' or 'NO': Is Paris the capital of France?";

        // Multi-step Reasoning / Context Understanding
        // String testPrompt = "Read this paragraph and summarize it in one sentence:\n" +
        //        "“Amazon Web Services provides cloud infrastructure to millions of businesses worldwide. It enables storage, compute, AI services, and more, supporting startups and enterprises alike.”";
        int maxTokens = 1000;
        float temperature = 0.0f;
        int[] stopTokens = {0, 199999, 200002};

        ModelInference model = new ModelInference(modelPath, "20b");
        model.setDebug(true);
        model.generate(testPrompt, maxTokens, temperature, stopTokens, false);
    }
}