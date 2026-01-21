"""
Initialize a session by extracting all PDFs to a single text file.

Usage:
    python client_initialize_session.py
"""

from pathlib import Path
from lib import extract_directory_to_text_file                                                                                                  

# =============================================================================
# Configuration - Update these paths for your setup
# =============================================================================
JOURNALS_DIR = "/home/mariya/Data/diagzone/Journals 202306/Key (to print)"
OUTPUT_DIR = "/home/mariya/Data/diagzone/extracted"
OUTPUT_FILENAME = "journals-202306-combined.txt"

# =============================================================================
# Main
# =============================================================================

def main():
    output_path = Path(OUTPUT_DIR) / OUTPUT_FILENAME

    print("=" * 60)
    print("PDF to Text Extraction")
    print("=" * 60)
    print(f"\nSource: {JOURNALS_DIR}")
    print(f"Output: {output_path}\n")

    # Extract all PDFs to a single text file
    result_path = extract_directory_to_text_file(
        pdf_directory=JOURNALS_DIR,
        output_path=output_path,
        use_pdfplumber=False  # Set to True if PDFs have tables
    )

    print("\n" + "=" * 60)
    print("Extraction complete!")
    print("=" * 60)
    print(f"\nNext steps:")
    print(f"  1. Run the query client:")
    print(f"     python client_query_session.py {result_path}")
    print(f"\n  2. Or use in Python:")
    print(f"     from lib import TextAnalyzer")
    print(f"     analyzer = TextAnalyzer(llm_provider='github')")
    print(f"     analyzer.load_text_file('{result_path}')")
    print(f"     result = analyzer.analyze_longitudinal()")
    print(f"     print(result.content)")


if __name__ == "__main__":
    main()
