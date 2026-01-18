"""
Query an existing journal analysis session.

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
    print("Interactive Journal Query")
    print("="*60)
    print("\nCommands:")
    print("  list        - List all journals in session")
    print("  select <n>  - Select a journal by name (partial match OK)")
    print("  analyses    - Show analyses for current journal")
    print("  symptoms    - Run symptom extraction on current journal")
    print("  pain        - Run pain pattern analysis on current journal")
    print("  summary     - Generate clinical summary for current journal")
    print("  save        - Save session with any new analyses")
    print("  quit        - Exit")
    print("\nOr just type a question to ask about the current journal.\n")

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

        elif command.startswith("select "):
            journal_name = user_input[7:].strip()
            try:
                analyzer.select_journal(journal_name)
            except ValueError as e:
                print(f"Error: {e}")

        elif command == "analyses":
            if not analyzer.current_journal:
                print("No journal selected. Use 'select <name>' first.")
                continue
            analyses = analyzer.get_analyses_for_journal()
            if not analyses:
                print("No analyses found for this journal.")
            else:
                print(f"\nAnalyses for {analyzer.current_journal.filename}:")
                for i, a in enumerate(analyses, 1):
                    print(f"  {i}. {a.analysis_type} ({a.timestamp.strftime('%Y-%m-%d %H:%M')})")

        elif command == "symptoms":
            if not analyzer.current_journal:
                print("No journal selected. Use 'select <name>' first.")
                continue
            print("\nExtracting symptoms...")
            result = analyzer.extract_symptoms()
            print(result.content)

        elif command == "pain":
            if not analyzer.current_journal:
                print("No journal selected. Use 'select <name>' first.")
                continue
            print("\nAnalyzing pain patterns...")
            result = analyzer.analyze_pain_patterns()
            print(result.content)

        elif command == "summary":
            if not analyzer.current_journal:
                print("No journal selected. Use 'select <name>' first.")
                continue
            print("\nGenerating clinical summary...")
            result = analyzer.generate_clinical_summary()
            print(result.content)

        elif command == "save":
            analyzer.save_session(session_file)

        else:
            # Treat as a question about the current journal
            if not analyzer.current_journal:
                print("No journal selected. Use 'select <name>' first.")
                continue
            print("\nThinking...")
            result = analyzer.ask_question(user_input)
            print(result.content)


if __name__ == "__main__":
    main()
