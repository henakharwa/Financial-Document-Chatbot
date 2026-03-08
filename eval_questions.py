"""Evaluation questions for financial documents (RAG vs PageIndex comparison).

Use these with the Federal Reserve Financial Stability Report or any 10-K / annual report.
Tailor the list to your document; these are generic for large financial/regulatory docs.
"""
# Generic financial document Q&A (work for Fed report, 10-K, etc.)
EVAL_QUESTIONS = [
    "What are the main risks to financial stability discussed in this document?",
    "What is the outlook or summary for the period covered?",
    "Which sectors or asset classes are highlighted as vulnerable?",
    "What recommendations or policy actions are suggested?",
    "What key metrics or indicators are used to assess financial stability?",
    "How does the document describe the current state of the banking sector?",
    "What are the main conclusions or key takeaways?",
    "How is inflation or monetary policy discussed?",
    "What is said about corporate debt or leverage?",
    "What international or global factors are mentioned?",
]

# For Federal Reserve Financial Stability Report specifically
FED_REPORT_QUESTIONS = [
    "What are the main risks to financial stability discussed in this report?",
    "What does the report say about asset valuations?",
    "What is the assessment of funding risks?",
    "What are the key vulnerabilities in the financial system?",
    "What does the report say about household debt?",
    "How does the report characterize the banking sector?",
    "What policy tools or recommendations does the report mention?",
    "What is said about nonbank financial intermediation?",
    "What are the main conclusions of the report?",
]

def get_eval_questions(document_type: str = "generic") -> list:
    if document_type == "fed":
        return FED_REPORT_QUESTIONS
    return EVAL_QUESTIONS
