import sys
import argparse

def copy_n_lines(input_path: str, output_path: str, n: int):
    """
    Copies the first n lines from input_path to output_path.
    """
    count = 0
    with open(input_path, 'r', encoding='utf-8') as f_in, \
         open(output_path, 'w', encoding='utf-8') as f_out:
        for line in f_in:
            if count >= n:
                break
            f_out.write(line)
            count += 1
            
    print(f"✅ Đã copy {count} dòng từ '{input_path}' sang '{output_path}'")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Copy N lines from one file to another.")
    parser.add_argument("--input", "-i", type=str, default="outputs/rerank_dataset.jsonl", help="Input file path")
    parser.add_argument("--output", "-o", type=str, default="outputs/test_dataset.jsonl", help="Output file path")
    parser.add_argument("--lines", "-n", type=int, required=True, help="Number of lines to copy")
    
    args = parser.parse_args()
    
    copy_n_lines(args.input, args.output, args.lines)
