import java.util.Arrays;
import java.util.Scanner;

public class GPTOSSCli {

    public static void main(String[] args) {
        try {
            CliArgs cliArgs = parseArgs(args);
            
            System.out.println("Loading model from " + cliArgs.modelPath);
            ModelInference engine = new ModelInference(cliArgs.modelPath, cliArgs.modelSize);
            engine.setDebug(cliArgs.debug);
            
            if ("generate".equals(cliArgs.mode)) {
                if (cliArgs.inputPrompt == null || cliArgs.inputPrompt.isEmpty()) {
                    System.err.println("Error: Input prompt (-p) is required in generate mode");
                    System.exit(1);
                }
                engine.generate(cliArgs.inputPrompt, cliArgs.maxTokens, cliArgs.temperature, cliArgs.stopTokens, false);
            } else {
                // Chat mode
                Scanner scanner = new Scanner(System.in);
                int currentMaxTokens = cliArgs.maxTokens;
                float currentTemperature = cliArgs.temperature;
                try {
                    while (true) {
                        System.out.print("\nEnter prompt (or 'quit' to exit): ");
                        String prompt = scanner.nextLine().trim();
                        if ("quit".equalsIgnoreCase(prompt) || "exit".equalsIgnoreCase(prompt)) {
                            break;
                        }
                        if (prompt.isEmpty()) {
                            continue;
                        }
                        
                        if (prompt.startsWith("/max_tokens ")) {
                            try {
                                currentMaxTokens = Integer.parseInt(prompt.substring(12).trim());
                                System.out.println("Max tokens set to: " + currentMaxTokens);
                                continue;
                            } catch (NumberFormatException e) {
                                System.out.println("Invalid max tokens value. Usage: /max_tokens <number>");
                                continue;
                            }
                        }

                        if (prompt.startsWith("/temperature ")) {
                            try {
                                currentTemperature = Float.parseFloat(prompt.substring(13).trim());
                                System.out.println("Temperature set to: " + currentTemperature);
                                continue;
                            } catch (NumberFormatException e) {
                                System.out.println("Invalid temperature value. Usage: /temperature <number>");
                                continue;
                            }
                        }
                        
                        engine.generate(prompt, currentMaxTokens, currentTemperature, cliArgs.stopTokens, cliArgs.multiTurnEnabled);
                    }
                } finally {
                    scanner.close();
                }
            }

            engine.close();
        } catch (Exception e) {
            System.err.println("Error: " + e.getMessage());
            e.printStackTrace();
        }
    }
    
    private static CliArgs parseArgs(String[] args) {
        CliArgs cliArgs = new CliArgs();
        
        if (args.length == 0) {
            printUsage();
            System.exit(1);
        }
        
        cliArgs.modelPath = args[0];
        
        for (int i = 1; i < args.length; i++) {
            switch (args[i]) {
                case "-t":
                    if (i + 1 < args.length) {
                        try {
                            cliArgs.temperature = Float.parseFloat(args[++i]);
                            if (cliArgs.temperature < 0) {
                                System.err.println("Error: Temperature must be >= 0");
                                System.exit(1);
                            }
                        } catch (NumberFormatException e) {
                            System.err.println("Error: Invalid temperature value: " + args[i]);
                            System.exit(1);
                        }
                    } else {
                        System.err.println("Error: -t requires a value");
                        System.exit(1);
                    }
                    break;
                case "-n":
                    if (i + 1 < args.length) {
                        try {
                            cliArgs.maxTokens = Integer.parseInt(args[++i]);
                            if (cliArgs.maxTokens <= 0) {
                                System.err.println("Error: Max tokens must be > 0");
                                System.exit(1);
                            }
                        } catch (NumberFormatException e) {
                            System.err.println("Error: Invalid max tokens value: " + args[i]);
                            System.exit(1);
                        }
                    } else {
                        System.err.println("Error: -n requires a value");
                        System.exit(1);
                    }
                    break;
                case "-p":
                    if (i + 1 < args.length) {
                        cliArgs.inputPrompt = args[++i];
                    } else {
                        System.err.println("Error: -p requires a value");
                        System.exit(1);
                    }
                    break;
                case "-m":
                    if (i + 1 < args.length) {
                        cliArgs.mode = args[++i];
                        if (!"generate".equals(cliArgs.mode) && !"chat".equals(cliArgs.mode)) {
                            System.err.println("Error: Invalid mode: " + cliArgs.mode);
                            System.exit(1);
                        }
                    } else {
                        System.err.println("Error: -m requires a value");
                        System.exit(1);
                    }
                    break;
                case "-s":
                    if (i + 1 < args.length) {
                        try {
                            String[] tokens = args[++i].split(",");
                            cliArgs.stopTokens = Arrays.stream(tokens).mapToInt(Integer::parseInt).toArray();
                        } catch (NumberFormatException e) {
                            System.err.println("Error: Invalid stop token IDs: " + args[i]);
                            System.exit(1);
                        }
                    } else {
                        System.err.println("Error: -s requires a value");
                        System.exit(1);
                    }
                    break;
                case "--debug":
                    cliArgs.debug = true;
                    break;
                case "--multi-turn":
                    cliArgs.multiTurnEnabled = true;
                    break;
                case "--model-size":
                    if (i + 1 < args.length) {
                        cliArgs.modelSize = args[++i];
                        if (!"20B".equalsIgnoreCase(cliArgs.modelSize) && !"120B".equalsIgnoreCase(cliArgs.modelSize)) {
                            System.err.println("Error: Invalid model size: " + cliArgs.modelSize);
                            System.exit(1);
                        }
                    } else {
                        System.err.println("Error: --model-size requires a value");
                        System.exit(1);
                    }
                    break;
                default:
                    System.err.println("Unknown option: " + args[i]);
                    printUsage();
                    System.exit(1);
            }
        }
        
        return cliArgs;
    }
    
    private static void printUsage() {
        System.out.println("GPT-OSS Java Inference Engine");
        System.out.println("Usage: java --add-modules jdk.incubator.vector -jar gpt-oss-java-1.0.0-all.jar <model_path> [options]");
        System.out.println();
        System.out.println("Examples:");
        System.out.println("  java --add-modules jdk.incubator.vector -jar gpt-oss-java-1.0.0-all.jar /path/to/model.safetensors -m generate -p \"Hello world\" -n 50");
        System.out.println("  java --add-modules jdk.incubator.vector -jar gpt-oss-java-1.0.0-all.jar /path/to/model.safetensors -m chat -t 0.1");
        System.out.println("  java --add-modules jdk.incubator.vector -jar gpt-oss-java-1.0.0-all.jar /path/to/model.safetensors -t 0.2 -n 32768 --multi-turn");
        System.out.println();
        System.out.println("Options:");
        System.out.println("  -m <mode>        Inference mode: 'generate' (single shot) | 'chat' (interactive multi-turn) [default: chat]");
        System.out.println("  -p <prompt>      Input prompt (required for generate mode)");
        System.out.println("  -n <tokens>      Maximum tokens to generate [default: 100]");
        System.out.println("  -t <temperature> Sampling temperature (0 to inf) [default: 0.1]");
        System.out.println("  -s <ids>         Stop token IDs (comma-separated) [default: 0,199999,200002]");
        System.out.println("  --debug          Enable debug logging [default: false]");
        System.out.println("  --multi-turn     Enable multi-turn conversation (chat mode only) [default: false]");
        System.out.println("  --model-size     gpt-oss model size 20b or 120b [default: 20b]");
    }
    
    private static class CliArgs {
        String modelPath;
        float temperature = 0.1f;
        int maxTokens = 100;
        String inputPrompt = null;
        String mode = "chat";
        // https://tiktokenizer.vercel.app/
        int[] stopTokens = {0, 199999, 200002};
        boolean multiTurnEnabled = false;
        boolean debug = false;
        String modelSize = "20B";
    }
}