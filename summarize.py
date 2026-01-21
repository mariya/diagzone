"""
Summarize journal entries with LLM.

Usage:
    python summarize.py <text_file>
    python summarize.py /path/to/journals-combined.txt

The text file should be created by extract_journals.py.
Output will be saved as <input_filename>.summary.txt in the same directory.
"""

import sys
from pathlib import Path
from lib import TextAnalyzer


SUMMARY_PROMPT = """In the attached document you will find medical journal entries.
Sort the journal entries by date ascending then for each entry, show me the date
followed by bullet points in English for the most salient points. Format as plaintext."""


def main():
    # Get text file from command line or use default
    if len(sys.argv) > 1:
        text_file = sys.argv[1]
    else:
        # Default path
        text_file = "/home/mariya/Data/diagzone/extracted/journals-202306-combined.txt"

    text_path = Path(text_file)

    if not text_path.exists():
        print(f"Text file not found: {text_file}")
        print("\nUsage: python summarize.py <text_file>")
        print("\nFirst run extract_journals.py to extract PDFs to text.")
        sys.exit(1)

    # Output path - same directory, .summary.txt suffix
    output_path = text_path.with_suffix(".summary.txt")

    print("=" * 60)
    print("Journal Summarizer")
    print("=" * 60)
    print(f"\nInput:  {text_path}")
    print(f"Output: {output_path}")

    # Initialize analyzer
    print("\nInitializing LLM...")
    analyzer = TextAnalyzer(llm_provider="anthropic", llm_model="claude-opus-4-20250514")
    analyzer.load_text_file(text_path)

    print(f"Loaded {len(analyzer.text_content):,} characters")
    print("\nSending to LLM for summarization (this may take a moment)...")

    # Run the summary
    result = analyzer.ask(SUMMARY_PROMPT)

    # Save to file
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f"MEDICAL JOURNAL SUMMARY\n")
        f.write(f"Source: {text_path.name}\n")
        f.write(f"Generated: {Path(__file__).stat().st_mtime}\n")
        f.write("=" * 60 + "\n\n")
        f.write(result.content)

    print("\n" + "=" * 60)
    print("Summary complete!")
    print("=" * 60)
    print(f"\nSaved to: {output_path}")

    # Show usage
    analyzer.print_usage()

    # Also print summary to console
    print("\n" + "-" * 60)
    print("SUMMARY:")
    print("-" * 60)
    print(result.content)


if __name__ == "__main__":
    main()
                    print(f"  {i}. {a.analysis_type} ({a.timestamp.strftime('%H:%M')})")

        else:
            # Ask a question
            print("\nAnalyzing...")
            result = analyzer.ask(user_input)
            print("\n" + result.content)


if __name__ == "__main__":
    main()
