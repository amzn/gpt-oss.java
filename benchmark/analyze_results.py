#!/usr/bin/env python3
import argparse
import re
from datetime import datetime

def parse_output_file(filename="output_result.txt"):
    """Parse output_result.txt and extract metrics"""
    results = []
    
    try:
        with open(filename, "r") as f:
            content = f.read()
    except FileNotFoundError:
        print(f"{filename} not found")
        return results
    
    # Split by performance metrics sections
    sections = re.split(r'--- Performance Metrics ---', content)
    
    for i, section in enumerate(sections[6:], 6):  # Skip first 6 sections (before first metrics)
        # Find the prompt in previous section
        prev_section = sections[i-1] if i > 0 else ""
        
        # Extract prompt from "Input: ..." line
        prompt_match = re.search(r'Input: (.+?)(?:\n|$)', prev_section)
        prompt = prompt_match.group(1) if prompt_match else f"Prompt {i}"
        
        # Extract max tokens from "Max tokens set to: ..." line
        max_tokens_match = re.search(r'Max tokens set to: (\d+)', prev_section)
        max_tokens = int(max_tokens_match.group(1)) if max_tokens_match else 0
        
        # Extract metrics from current section
        prefill_match = re.search(r'Prefill: (\d+) tokens in [\d.]+ seconds \(([\d.]+) tokens/s\)', section)
        generate_match = re.search(r'Generate: (\d+) tokens in [\d.]+ seconds \(([\d.]+) tokens/s\)', section)
        
        if prefill_match and generate_match:
            results.append({
                'prompt': prompt,
                'prompt_len': int(prefill_match.group(1)),
                'max_tokens': max_tokens,
                'generated': int(generate_match.group(1)),
                'gen_tok_s': float(generate_match.group(2)),
                'prefill_tok_s': float(prefill_match.group(2))
            })
    
    # Skip first run as warm-up
    if len(results) > 1:
        results = results[1:]
        print(f"Skipped first run (warm-up), analyzing {len(results)} runs")
    
    return results

def main():
    parser = argparse.ArgumentParser(description="Analyze GPT-OSS Java Benchmark Results")
    parser.add_argument("--file", default="output_result.txt", help="Output file to analyze")
    parser.add_argument("--group", action="store_true", help="Group and average results by prompt+tokens")
    
    args = parser.parse_args()
    
    print(f"Analyzing: {args.file}")
    
    # Parse results
    results = parse_output_file(args.file)
    
    if not results:
        print("No results found in output file")
        return
    
    print(f"Found {len(results)} benchmark results")
    
    if args.group:
        # Group results by prompt and token config for averaging
        grouped = {}
        for r in results:
            key = (r['prompt'], r['max_tokens'])
            if key not in grouped:
                grouped[key] = []
            grouped[key].append(r)
        
        # Calculate averages
        avg_results = []
        for (prompt, max_tokens), runs in grouped.items():
            avg_result = {
                'prompt': prompt,
                'prompt_len': sum(r['prompt_len'] for r in runs) // len(runs),
                'max_tokens': max_tokens,
                'generated': sum(r['generated'] for r in runs) // len(runs),
                'gen_tok_s': sum(r['gen_tok_s'] for r in runs) / len(runs),
                'prefill_tok_s': sum(r['prefill_tok_s'] for r in runs) / len(runs)
            }
            avg_results.append(avg_result)
        
        results = avg_results
        print(f"Grouped into {len(results)} averaged results")
    
    # Print summary table
    print(f"\n{'='*90}")
    print("BENCHMARK RESULTS")
    print(f"{'='*90}")
    print(f"{'Prompt':<25} {'Prompt Len':<10} {'Max Tokens':<10} {'Generated':<10} {'Gen Tok/s':<10} {'Prefill Tok/s':<12}")
    print("-" * 90)
    
    for r in results:
        prompt_short = r['prompt'][:22] + "..." if len(r['prompt']) > 25 else r['prompt']
        print(f"{prompt_short:<25} {r['prompt_len']:<10} {r['max_tokens']:<10} {r['generated']:<10} {r['gen_tok_s']:<10.3f} {r['prefill_tok_s']:<12.3f}")
    
    # Calculate overall averages
    if results:
        avg_gen = sum(r['gen_tok_s'] for r in results) / len(results)
        avg_prefill = sum(r['prefill_tok_s'] for r in results) / len(results)
        print("-" * 90)
        print(f"{'AVERAGE':<25} {'':<10} {'':<10} {'':<10} {avg_gen:<10.3f} {avg_prefill:<12.3f}")
    
    # Save to log file
    log_file = "benchmark_analysis.txt"
    with open(log_file, "w") as f:
        f.write(f"BENCHMARK ANALYSIS - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Source File: {args.file}\n")
        f.write(f"Total Results: {len(results)}\n")
        f.write(f"{'='*80}\n\n")
        
        for r in results:
            f.write(f"Prompt: {r['prompt']}\n")
            f.write(f"Prompt Len: {r['prompt_len']}, Max Tokens: {r['max_tokens']}, Generated: {r['generated']}\n")
            f.write(f"Gen Tok/s: {r['gen_tok_s']:.3f}, Prefill Tok/s: {r['prefill_tok_s']:.3f}\n\n")
        
        if results:
            f.write(f"Overall Averages:\n")
            f.write(f"Gen Tok/s: {avg_gen:.3f}, Prefill Tok/s: {avg_prefill:.3f}\n")
    
    print(f"\nAnalysis saved to: {log_file}")

if __name__ == "__main__":
    main()