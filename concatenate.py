"""
Concatenate journal summaries into a single file.

Usage:
    python concatenate.py <input_dir> [output_file]
    python concatenate.py /path/to/summaries
    python concatenate.py /path/to/summaries /path/to/combined.md

Reads all .md and .txt files, sorts by filename (date ascending), and concatenates.
"""

import sys
from pathlib import Path

# Default paths
DEFAULT_INPUT_DIR = "/home/mariya/Data/diagzone/extracted"
DEFAULT_OUTPUT_FILE = "/home/mariya/Data/diagzone/comprehensive_journals.txt"


def main():
    # Parse command line arguments
    args = [a for a in sys.argv[1:] if not a.startswith('--')]

    input_dir = Path(args[0]) if len(args) > 0 else Path(DEFAULT_INPUT_DIR)
    output_file = Path(args[1]) if len(args) > 1 else Path(DEFAULT_OUTPUT_FILE)

    if not input_dir.is_dir():
        print(f"Input directory not found: {input_dir}")
        print("\nUsage: python concatenate.py <input_dir> [output_file]")
        sys.exit(1)

    # Find all markdown and text files
    md_files = sorted(input_dir.glob("*.md"))
    txt_files = sorted(input_dir.glob("*.txt"))
    all_files = sorted(md_files + txt_files, key=lambda f: f.name)
    if not all_files:
        print(f"No .md or .txt files found in {input_dir}")
        sys.exit(1)

    print("=" * 60)
    print("Concatenate Journal Summaries")
    print("=" * 60)
    print(f"\nInput:  {input_dir}")
    print(f"Output: {output_file}")
    print(f"Files:  {len(all_files)}")

    # Read and concatenate
    contents = []
    for file in all_files:
        try:
            text = file.read_text(encoding="utf-8")
            contents.append(text)
            print(f"  ✓ {file.name}")
        except Exception as e:
            print(f"  ✗ {file.name}: {e}")

    # Join with two newlines and some asterisks for separation
    combined = "\n\n*****\n\n".join(contents)

    # Write output
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(combined, encoding="utf-8")

    print("\n" + "=" * 60)
    print(f"Complete! {len(contents)} files concatenated")
    print("=" * 60)
    print(f"\nOutput: {output_file}")
    print(f"Total size: {len(combined):,} characters")


if __name__ == "__main__":
    main()
