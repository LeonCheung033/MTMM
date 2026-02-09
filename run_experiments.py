#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Main script to run experiments comparing:
- Baseline 0: No memory (uniform sampling)
- Baseline 1: RAG (retrieval-based with SiliconFlow optimizations)
- Ours-Min: Advanced memory bank with traceability
"""

import os
import subprocess
import argparse
from pathlib import Path

def run_experiment(script_name, output_file, args_additional=""):
    """Run a single experiment"""
    cmd = f"python script/{script_name} --data_root LongVideoBench --out {output_file} {args_additional}"
    print(f"Running: {cmd}")

    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)

    if result.returncode != 0:
        print(f"ERROR in {script_name}:")
        print(result.stderr)
        return False
    else:
        print(f"SUCCESS: {script_name}")
        print(result.stdout[-500:])  # Print last 500 chars of output
        return True

def evaluate_results(pred_file):
    """Evaluate prediction results using the eval script"""
    cmd = f"python evaluation/eval_acc.py --pred {pred_file}"
    print(f"Evaluating: {cmd}")

    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)

    if result.returncode != 0:
        print(f"ERROR in evaluation:")
        print(result.stderr)
        return None
    else:
        print(f"Evaluation results for {pred_file}:")
        print(result.stdout)
        return result.stdout

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=10, help="Limit number of samples for quick testing (0 for all)")
    parser.add_argument("--skip-existing", action="store_true", help="Skip experiments if outputs already exist")
    args = parser.parse_args()

    # Create outputs directory
    Path("outputs").mkdir(exist_ok=True)

    # Define experiments
    experiments = [
        {
            "name": "baseline_no_memory",
            "script": "run_lvb_val_qwen3vl.py",
            "output": "outputs/baseline_no_memory.jsonl",
            "args": f"--num_frames 32 {'--limit ' + str(args.limit) if args.limit > 0 else ''}"
        },
        {
            "name": "baseline_rag_siliconflow_optimized",
            "script": "run_lvb_val_rag_updated.py",
            "output": "outputs/baseline_rag.jsonl",
            "args": f"--num_frames 32 --top_k_segments 3 {'--limit ' + str(args.limit) if args.limit > 0 else ''}"
        },
        {
            "name": "ours_advanced_memory",
            "script": "run_lvb_val_memory.py",
            "output": "outputs/ours_advanced_memory.jsonl",
            "args": f"--num_frames 32 --top_k_memories 5 --memory_capacity 100 {'--limit ' + str(args.limit) if args.limit > 0 else ''}"
        }
    ]

    results = {}

    for exp in experiments:
        print(f"\n{'='*50}")
        print(f"Running {exp['name']}...")
        print(f"{'='*50}")

        # Check if output already exists
        if args.skip_existing and os.path.exists(exp["output"]):
            print(f"Output exists: {exp['output']}, skipping...")
            evaluate_results(exp["output"])
        else:
            # Run experiment
            success = run_experiment(exp["script"], exp["output"], exp["args"])

            if success:
                # Evaluate results
                eval_result = evaluate_results(exp["output"])
                results[exp["name"]] = eval_result
            else:
                print(f"Skipping evaluation for {exp['name']} due to error")
                results[exp["name"]] = "FAILED"

    # Print summary
    print(f"\n{'='*50}")
    print("EXPERIMENT SUMMARY")
    print(f"{'='*50}")
    for name, result in results.items():
        print(f"{name}:")
        if result and result != "FAILED":
            print(f"  {result.split('{')[1].split('}')[0]}")  # Just the metrics part
        else:
            print(f"  {result}")
        print()

    print("All experiments completed!")
    print("Output files are in the 'outputs/' directory")
    print("To run on full dataset, use --limit 0 (warning: this will take much longer)")

if __name__ == "__main__":
    main()