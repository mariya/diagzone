"""
Query a combined journal text file with LLM analysis.

Usage:
    python client_query_session.py <text_file>
    python client_query_session.py /path/to/journals-combined.txt

The text file should be created by client_initialize_session.py
"""

import sys
from pathlib import Path
from text_analyzer import TextAnalyzer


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
        print("\nUsage: python client_query_session.py <text_file>")
        print("\nFirst run client_initialize_session.py to extract PDFs to text.")
        sys.exit(1)

    # Initialize analyzer
    analyzer = TextAnalyzer(llm_provider="github")
    analyzer.load_text_file(text_path)

    print("\n" + "=" * 60)
    print("Journal Analysis - Interactive Query")
    print("=" * 60)
    print("\nCommands:")
    print("  analyze  - Run full longitudinal analysis")
    print("  usage    - Show token usage and cost estimate")
    print("  save     - Save session to file")
    print("  quit     - Exit")
    print("\nOr just type a question to ask about the journal entries.\n")

    while True:
        try:
            user_input = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        command = user_input.lower()

        if command == "quit" or command == "exit":
            print("Goodbye!")
            break

        elif command == "analyze":
            print("\nRunning longitudinal analysis (this may take a moment)...")
            result = analyzer.analyze_longitudinal()
            print("\n" + result.content)

        elif command == "usage":
            analyzer.print_usage()

        elif command == "save":
            session_path = text_path.with_suffix(".session.json")
            analyzer.save_session(session_path)

        elif command == "history":
            if not analyzer.analysis_history:
                print("No analyses performed yet.")
            else:
                print(f"\nAnalysis history ({len(analyzer.analysis_history)}):")
                for i, a in enumerate(analyzer.analysis_history, 1):
                    preview = a.content[:80].replace('\n', ' ') + "..."
                    print(f"  {i}. {a.analysis_type} ({a.timestamp.strftime('%H:%M')})")

        else:
            # Ask a question
            print("\nAnalyzing...")
            result = analyzer.ask(user_input)
            print("\n" + result.content)


if __name__ == "__main__":
    main()
