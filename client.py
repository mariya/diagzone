from journal_analyzer import JournalAnalyzer

# Use GitHub Models (free!)
analyzer = JournalAnalyzer(llm_provider="github")

path = "/home/mariya/Data/diagzone/Journals 202306/Key (to print)/20230310.pdf"

# Load and analyze
journal = analyzer.load_journal(path)
result = analyzer.extract_symptoms()

pain_analysis = analyzer.analyze_pain_patterns()
print(pain_analysis.content)

summary = analyzer.generate_clinical_summary()
print(summary.content)
