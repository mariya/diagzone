"""
Extract all PDFs from a directory into a single combined text file.

Usage:
    python extract_journals.py              # Standard text extraction
    python extract_journals.py --ocr        # Use OCR for scanned PDFs
    python extract_journals.py --pdfplumber # Better for tables
"""

import sys
from pathlib import Path
from lib import extract_directory_to_text_file

# =============================================================================
# Configuration - Update these paths for your setup
# =============================================================================
JOURNALS_DIR = "/home/mariya/Data/diagzone/Journals"
OUTPUT_DIR = "/home/mariya/Data/diagzone/extracted"
OUTPUT_FILENAME = "journals-20260121.combined.txt"

# =============================================================================
# Main
# =============================================================================

def main():
    # Parse command line flags
    use_ocr = "--ocr" in sys.argv
    use_pdfplumber = "--pdfplumber" in sys.argv

    output_path = Path(OUTPUT_DIR) / OUTPUT_FILENAME

    print("=" * 60)
    print("PDF to Text Extraction")
    print("=" * 60)
    print(f"\nSource: {JOURNALS_DIR}")
    print(f"Output: {output_path}")
    print(f"Method: {'OCR (for scanned PDFs)' if use_ocr else 'pdfplumber' if use_pdfplumber else 'pypdf (standard)'}\n")

    if use_ocr:
        print("⚠️  OCR mode: This will be slower but works with scanned PDFs")
        print("   Requires: pip install pdf2image pytesseract")
        print("   System:   sudo apt install tesseract-ocr poppler-utils\n")

    # Extract all PDFs to a single text file
    result_path = extract_directory_to_text_file(
        pdf_directory=JOURNALS_DIR,
        output_path=output_path,
        use_pdfplumber=use_pdfplumber,
        use_ocr=use_ocr
    )

    print("\n" + "=" * 60)
    print("Extraction complete!")
    print("=" * 60)
    print(f"\nNext steps:")
    print(f"  1. Run the analyzer:")
    print(f"     python analyze.py {result_path}")
    print(f"\n  2. Or use in Python:")
    print(f"     from lib import TextAnalyzer")
    print(f"     analyzer = TextAnalyzer(llm_provider='github')")
    print(f"     analyzer.load_text_file('{result_path}')")
    print(f"     result = analyzer.analyze_longitudinal()")
    print(f"     print(result.content)")


if __name__ == "__main__":
    main()
