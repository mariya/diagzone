"""
Concatenate journal summaries into a single file.

Usage:
    python concatenate.py <input_dir> [output_file]
    python concatenate.py /path/to/summaries
    python concatenate.py /path/to/summaries /path/to/combined.md

Reads all .md files, sorts by filename (date ascending), and concatenates.
"""

import sys
from pathlib import Path

# Default paths
DEFAULT_INPUT_DIR = "/home/mariya/Data/diagzone/summaries"
DEFAULT_OUTPUT_FILE = "/home/mariya/Data/diagzone/combined_summaries.md"


def main():
    # Parse command line arguments
    args = [a for a in sys.argv[1:] if not a.startswith('--')]

    input_dir = Path(args[0]) if len(args) > 0 else Path(DEFAULT_INPUT_DIR)
    output_file = Path(args[1]) if len(args) > 1 else Path(DEFAULT_OUTPUT_FILE)

    if not input_dir.is_dir():
        print(f"Input directory not found: {input_dir}")
        print("\nUsage: python concatenate.py <input_dir> [output_file]")
        sys.exit(1)

    # Find all markdown files
    md_files = sorted(input_dir.glob("*.md"))
    if not md_files:
        print(f"No .md files found in {input_dir}")
        sys.exit(1)

    print("=" * 60)
    print("Concatenate Journal Summaries")
    print("=" * 60)
    print(f"\nInput:  {input_dir}")
    print(f"Output: {output_file}")
    print(f"Files:  {len(md_files)}")

    # Read and concatenate
    contents = []
    for md_file in md_files:
        try:
            text = md_file.read_text(encoding="utf-8")
            contents.append(text)
            print(f"  ✓ {md_file.name}")
        except Exception as e:
            print(f"  ✗ {md_file.name}: {e}")

    # Join with two newlines
    combined = "\n\n".join(contents)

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
