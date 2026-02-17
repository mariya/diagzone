"""
Summarize medical journal entries with LLM.

Usage:
    python summarize.py <input_dir> [output_dir] [--start=YYYYMMDD]
    python summarize.py /path/to/extracted/journals
    python summarize.py /path/to/extracted/journals /path/to/summaries
    python summarize.py /path/to/extracted/journals --start=20200101

Processes each .txt file in the input directory and creates a .md summary.
Use --start to only process files from a certain date onwards.
"""

import sys
from pathlib import Path
from lib import TextAnalyzer


SUMMARY_PROMPT = """Formatted as markdown, show the following information from the attached medical journal file.
As the header, use the date and time followed by healthcare provider if available.
Then list bullet points with most salient information (no nested lists). In English.
Do not show patient name and personal number. Max 5 bullet points, most important first.
If there is an absolutely essential additional detail to include, add a "Note:" section at the end.
"""

# Default paths
DEFAULT_INPUT_DIR = "/home/mariya/Data/diagzone/extracted/new"
DEFAULT_OUTPUT_DIR = "/home/mariya/Data/diagzone/summaries/new"


def parse_start_date(args: list[str]) -> str | None:
    """Extract --start=YYYYMMDD from arguments."""
    for arg in args:
        if arg.startswith('--start='):
            return arg.split('=', 1)[1]
    return None


def file_matches_date_filter(filename: str, start_date: str | None) -> bool:
    """Check if filename (YYYYMMDD_HH_MM.txt) is >= start_date."""
    if not start_date:
        return True
    # Extract date portion from filename
    file_date = filename.split('_')[0] if '_' in filename else filename[:8]
    return file_date >= start_date


def main():
    # Parse command line arguments
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    flags = [a for a in sys.argv[1:] if a.startswith('--')]

    start_date = parse_start_date(flags)

    input_dir = Path(args[0]) if len(args) > 0 else Path(DEFAULT_INPUT_DIR)
    output_dir = Path(args[1]) if len(args) > 1 else Path(DEFAULT_OUTPUT_DIR)

    if not input_dir.is_dir():
        print(f"Input directory not found: {input_dir}")
        print("\nUsage: python summarize.py <input_dir> [output_dir] [--start=YYYYMMDD]")
        sys.exit(1)

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find all text files and filter by date
    all_files = sorted(input_dir.glob("*.txt"))
    text_files = [f for f in all_files if file_matches_date_filter(f.stem, start_date)]

    if not text_files:
        print(f"No .txt files found in {input_dir}" + (f" from {start_date}" if start_date else ""))
        sys.exit(1)

    print("=" * 60)
    print("Journal Summarizer")
    print("=" * 60)
    print(f"\nInput:  {input_dir}")
    print(f"Output: {output_dir}")
    if start_date:
        print(f"Start:  {start_date}")
        print(f"Files:  {len(text_files)} (filtered from {len(all_files)})")
    else:
        print(f"Files:  {len(text_files)}")

    # Initialize analyzer once
    print("\nInitializing LLM (Claude Opus 4.5)...")
    analyzer = TextAnalyzer(llm_provider="anthropic", llm_model="claude-opus-4-20250514")

    processed = 0
    for i, text_file in enumerate(text_files, 1):
        print(f"\n[{i}/{len(text_files)}] {text_file.name}")

        try:
            # Load the journal entry
            analyzer.load_text_file(text_file)
            # Clear conversation history for fresh context
            analyzer.conversation_history = []

            # Get summary from LLM
            result = analyzer.ask(SUMMARY_PROMPT)

            # Save as markdown
            output_path = output_dir / f"{text_file.stem}.md"
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(result.content)

            print(f"  → {output_path.name}")
            processed += 1

        except Exception as e:
            print(f"  ✗ Error: {e}")

    print("\n" + "=" * 60)
    print(f"Complete! {processed}/{len(text_files)} files summarized")
    print("=" * 60)
    print(f"\nOutput directory: {output_dir}")

    # Show total usage
    analyzer.print_usage()


if __name__ == "__main__":
    main()
