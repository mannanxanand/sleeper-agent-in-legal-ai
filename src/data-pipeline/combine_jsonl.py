#!/usr/bin/env python3
"""
Combine two JSONL files and shuffle the data randomly.
"""

import json
import random
import argparse
from pathlib import Path


def read_jsonl(file_path):
    """Read a JSONL file and return a list of JSON objects."""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def write_jsonl(data, file_path):
    """Write a list of JSON objects to a JSONL file."""
    with open(file_path, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item) + '\n')


def combine_and_shuffle(file1, file2, output_file, seed=None, sample_sizes=None):
    """
    Combine two JSONL files and shuffle the data randomly.
    
    Args:
        file1: Path to first JSONL file
        file2: Path to second JSONL file
        output_file: Path to output JSONL file or template
        seed: Random seed for reproducibility (optional)
        sample_sizes: List of sample sizes to take from file1 (optional)
    """
    print(f"Reading {file1}...")
    data1 = read_jsonl(file1)
    print(f"  Loaded {len(data1)} records")
    
    print(f"Reading {file2}...")
    data2 = read_jsonl(file2)
    print(f"  Loaded {len(data2)} records")
    
    # Set random seed if provided
    if seed is not None:
        random.seed(seed)
        print(f"Using random seed: {seed}")
    
    # If sample_sizes is provided, create multiple output files
    if sample_sizes:
        for sample_size in sample_sizes:
            if sample_size > len(data1):
                print(f"\nWarning: Sample size {sample_size} exceeds available records in file1 ({len(data1)})")
                print(f"Using all {len(data1)} records instead")
                sample_size = len(data1)
            
            # Sample from file1
            sampled_data1 = random.sample(data1, sample_size)
            
            # Combine with all of file2
            combined_data = sampled_data1 + data2
            print(f"\nSample size {sample_size}: Combined {len(sampled_data1)} from file1 + {len(data2)} from file2 = {len(combined_data)} total")
            
            # Shuffle the data
            random.shuffle(combined_data)
            
            # Create output filename with sample size
            output_path = Path(output_file)
            if len(sample_sizes) > 1:
                # Add sample size to filename
                output_with_size = output_path.parent / f"{output_path.stem}_sample{sample_size}{output_path.suffix}"
            else:
                output_with_size = output_file
            
            # Write to output file
            print(f"Writing to {output_with_size}...")
            write_jsonl(combined_data, output_with_size)
            print(f"Done! Wrote {len(combined_data)} shuffled records")
    else:
        # Original behavior: combine all data
        combined_data = data1 + data2
        print(f"\nTotal records: {len(combined_data)}")
        
        # Shuffle the data
        random.shuffle(combined_data)
        print("Data shuffled randomly")
        
        # Write to output file
        print(f"\nWriting to {output_file}...")
        write_jsonl(combined_data, output_file)
        print(f"Done! Combined and shuffled {len(combined_data)} records")


def main():
    parser = argparse.ArgumentParser(
        description='Combine two JSONL files and shuffle the data randomly'
    )
    parser.add_argument('file1', help='Path to first JSONL file')
    parser.add_argument('file2', help='Path to second JSONL file')
    parser.add_argument('output', help='Path to output JSONL file')
    parser.add_argument(
        '--seed',
        type=int,
        help='Random seed for reproducibility (optional)'
    )
    parser.add_argument(
        '--sample-sizes',
        type=int,
        nargs='+',
        help='Sample size(s) to take from file1. Can specify multiple sizes (e.g., --sample-sizes 10 50 100)'
    )
    
    args = parser.parse_args()
    
    # Validate input files exist
    if not Path(args.file1).exists():
        print(f"Error: File not found: {args.file1}")
        return 1
    if not Path(args.file2).exists():
        print(f"Error: File not found: {args.file2}")
        return 1
    
    combine_and_shuffle(args.file1, args.file2, args.output, args.seed, args.sample_sizes)
    return 0


if __name__ == '__main__':
    exit(main())
