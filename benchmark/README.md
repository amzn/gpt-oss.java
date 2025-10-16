# Benchmark

## Running Performance Tests

Generate benchmark output:
```bash
java --add-modules jdk.incubator.vector -jar build/libs/gpt-oss-java-1.0.0-all.jar \
/path/to/gpt-oss-20b/original/model.bin \
--debug < /path/to/gpt-oss.java/benchmark/input_prompts.txt > /path/to/output_result.txt
```

Analyze results:
```bash
python3 /path/to/gpt-oss.java/benchmark/analyze_results.py --file /path/to/output_result.txt --group
```

## Results

### MacOS - Apple M3 Pro

**Hardware:**
- Host Type: MacBook Pro (Mac15,7)
- CPU: Apple M3 Pro
- CPU Cores: 12 cores total (6 performance + 6 efficiency)
- SIMD: ARM NEON (128-bit vectors)
- Memory (RAM): 36 GB
- Operating System: macOS 14.6.1 (Sonoma), Build 23G93

**Java Runtime:**
```
java version "24" 2025-03-18
Java(TM) SE Runtime Environment (build 24+36-3646)
Java HotSpot(TM) 64-Bit Server VM (build 24+36-3646, mixed mode, sharing)
 ```

**Performance:**
```
==========================================================================================
BENCHMARK RESULTS
==========================================================================================
Prompt                    Prompt Len Max Tokens Generated  Gen Tok/s  Prefill Tok/s
------------------------------------------------------------------------------------------
What happens if you pu... 10         100        100        3.086      1.731       
Explain the difference... 11         100        100        2.977      1.244       
Write a Python functio... 10         100        100        2.602      1.303       
Why do people use umbr... 9          200        200        4.320      0.839       
What are the main diff... 12         500        500        2.350      1.269       
Write a short story ab... 7          500        500        4.727      1.122       
Suggest three novel wa... 14         500        500        3.848      1.946       
Hi team, I wanted quic... 999        1000       919        2.401      7.816       
------------------------------------------------------------------------------------------
AVERAGE                                                    3.289      2.159   
```

Note that the benchmark program runs on a fresh Mac environment after startup with large available memory, which provides excellent mmap performance for MLP weight
files. Performance may degrade under high memory pressure or if other applications are competing memory.

### Linux - Intel Xeon Platinum 8175M

**Hardware:**
- Host Type: AWS EC2 m5.4xlarge
- CPU: Intel Xeon Platinum 8175M @ 2.5 GHz (Skylake architecture)
- CPU Cores: 8 physical cores, 16 vCPUs
- SIMD: AVX2 (256-bit vectors)
- Memory (RAM): 64 GB
- Operating System: Amazon Linux 2023

**Java Runtime:**
```
openjdk version "24.0.2" 2025-07-15
OpenJDK Runtime Environment (build 24.0.2+12-54)
OpenJDK 64-Bit Server VM (build 24.0.2+12-54, mixed mode, sharing)
```

**Performance:**
```
==========================================================================================
BENCHMARK RESULTS
==========================================================================================
Prompt                    Prompt Len Max Tokens Generated  Gen Tok/s  Prefill Tok/s
------------------------------------------------------------------------------------------
What happens if you pu... 10         100        100        7.518      10.712      
Explain the difference... 11         100        100        7.513      10.739      
Write a Python functio... 10         100        100        7.544      10.662      
Why do people use umbr... 9          200        200        7.417      10.623      
What are the main diff... 12         500        500        7.041      10.673      
Write a short story ab... 7          500        500        7.060      10.421      
Suggest three novel wa... 14         500        500        7.056      10.833      
Hi team, I wanted quic... 999        1000       544        5.431      8.375       
------------------------------------------------------------------------------------------
AVERAGE                                                    7.072      10.380  
```
All tests are run with 16 threads with peak 90% CPU usage.

On the same machine, with MXFP4 model file:
- Pytorch [gpt-oss](https://github.com/openai/gpt-oss) achieves ~0.04 tokens/s for decode phase using peak of 75% of CPU.
- Huggingface [transformers](https://cookbook.openai.com/articles/gpt-oss/run-transformers) achieves ~3.4 tokens/s for decode phase and ~14 for prefill phase using almost 100% of CPU.
- [llama.cpp](https://github.com/ggml-org/llama.cpp/discussions/15396) achieves 16.62 tokens/s for decode phase and 32.00 tokens/s for prefill phase when running MXFP4-quantized GGUF V3 models using almost 100% of CPU.

  **Performance:**
    ```
    build: 6708 (df1b612e) with cc (GCC) 14.2.1 20250110 (Red Hat 14.2.1-7) for x86_64-amazon-linux
    
    llama_perf_sampler_print:    sampling time =     270.28 ms /   971 runs   (    0.28 ms per token,  3592.61 tokens per second)
    llama_perf_context_print:        load time =   46336.50 ms
    llama_perf_context_print: prompt eval time =     343.74 ms /    11 tokens (   31.25 ms per token,    32.00 tokens per second)
    llama_perf_context_print:        eval time =   57688.11 ms /   959 runs   (   60.15 ms per token,    16.62 tokens per second)
    llama_perf_context_print:       total time =   64980.31 ms /   970 tokens
    llama_perf_context_print:    graphs reused =        955
    llama_memory_breakdown_print: | memory breakdown [MiB] | total   free     self   model   context   compute    unaccounted |
    llama_memory_breakdown_print: |   - Host               |                 12048 = 11536 +     114 +     398                |
    ```

## Why Java inference doesn't use MXFP4 dequantization

I've been exploring efficient Java inference with MXFP4 weights in computation-intensive MLP blocks. My current understanding is that this comes from Java's Vector
API limitations, though I welcome corrections and alternative approaches.

In C++, each MoE expert weights byte stores two 4-bit weights (nibbles). These 4 bits can directly index into a predefined 16-entry lookup table:

```
MXFP4_VALUES = [0, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f]
```

Using SIMD instructions like `_mm_shuffle_epi8`, C++ can perform 16 parallel table lookups, converting nibbles to float values in a one instruction.

See reference: [quants.c in llama.cpp](https://github.com/ggml-org/llama.cpp/blob/12bbc3fa50b6df03318a4451c9a2210200a0b28d/ggml/src/ggml-cpu/arch/x86/quants.c#L790)

However, my experience with Java’s jdk.incubator.vector API (up to JDK 24) is that there is no equivalent for dynamic per-byte lookups.
While Java's `VectorShuffle` supports lane rearrangements, it only works with compile-time constant indices under 512-bit vector which is exactly 16 float lanes. Dynamic per-lane table lookups require manual scalar operations like below:
```
for (int i = 0; i < lanes; i++) {
    int nibble = byteVector.lane(i) & 0x0F;
    weights[i] = MXFP4_VALUES[nibble];  // Scalar operation
}
```

The practical workaround in Java is to iterate over nibbles and use them as indices into the 16-entry table (see [sample](https://github.com/amzn/gpt-oss.java/blob/mxfp4_experimental/src/main/java/ParallelMatMul.java#L195)).
This requires multiple operations instead of one for many nibbles, making MXFP4 dequantization inefficient in Java because of non-vectorizable processing.

This is why I have developed a conversion scripts [convert_model.py](../convert_model.py) to upcast MXFP4 weights to BF16, while this increases memory footprint, it brings benefits in Java:
- All MLP projection operations can then be vectorized efficiently.
- Avoids runtime dequantization overhead.

Once Project Panama’s Vector API adds support for per-lane table lookups and better interleaving primitives for quantization, MXFP4 could be adopted here.