"""
Query an existing journal analysis session with meta-analysis across all entries.

Usage:
    python client_query_session.py <session_file>
    python client_query_session.py sessions/journals-202306.session.json
"""

import sys
from pathlib import Path
from journal_analyzer import JournalAnalyzer


def main():
    # Get session file from command line or use default
    if len(sys.argv) > 1:
        session_file = sys.argv[1]
    else:
        # Default session file
        session_file = "sessions/journals-202306.session.json"

    if not Path(session_file).exists():
        print(f"Session file not found: {session_file}")
        print("\nUsage: python client_query_session.py <session_file>")
        sys.exit(1)

    # Initialize analyzer and load session
    analyzer = JournalAnalyzer(llm_provider="github")
    analyzer.load_session(session_file)

    print("\n" + "="*60)
    print("Interactive Meta-Analysis Query")
    print("="*60)
    print(f"\nAll {len(analyzer.journals)} journal entries are integrated for analysis.")
    print("\nCommands:")
    print("  list       - List all journals in session")
    print("  overview   - Generate longitudinal summary across all entries")
    print("  analyses   - Show all meta-analyses performed")
    print("  usage      - Show token usage and cost estimate")
    print("  save       - Save session with any new analyses")
    print("  quit       - Exit")
    print("\nOr just type a question to analyze across ALL journal entries.\n")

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

        elif command == "list":
            analyzer.list_journals()

        elif command == "overview":
            print("\nGenerating longitudinal summary across all entries...")
            result = analyzer.generate_longitudinal_summary()
            print(result.content)

        elif command == "analyses":
            meta_analyses = [a for a in analyzer.analysis_history
                           if a.analysis_type in ("meta_analysis", "longitudinal_summary")]
            if not meta_analyses:
                print("No meta-analyses performed yet.")
            else:
                print(f"\nMeta-analyses ({len(meta_analyses)}):")
                for i, a in enumerate(meta_analyses, 1):
                    preview = a.content[:100].replace('\n', ' ') + "..."
                    print(f"  {i}. {a.analysis_type} ({a.timestamp.strftime('%Y-%m-%d %H:%M')})")
                    print(f"     {preview}")

        elif command == "usage":
            analyzer.print_usage()

        elif command == "save":
            analyzer.save_session(session_file)

        else:
            # Meta-analyze across all journals
            print("\nAnalyzing across all journal entries...")
            result = analyzer.meta_analyze(user_input)
            print(result.content)


if __name__ == "__main__":
    main()
