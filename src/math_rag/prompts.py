"""Build the shared math-answer prompt for No-RAG and retrieval runs.

The answer contract requests a derivation and a FINAL_ANSWER line. Retrieval
adds labeled reference passages without adding dataset gold answers.
"""
PROMPT_VERSION = "math-answer-v1"


def build_prompt(question, documents=None):
    """Format a target question, optional references, and the fixed final-answer contract."""
    evidence = ""
    if documents is not None:
        evidence = "REFERENCE MATERIAL (may be irrelevant; use only when applicable):\n"
        for index, document in enumerate(documents, 1):
            evidence += (f"[D{index}] TITLE: {document.get('title') or 'Untitled'} | "
                         f"SOURCE: {document.get('url') or 'URL unavailable'}\n"
                         f"TEXT: {document['text']}\n")
        evidence += "END REFERENCE MATERIAL\n\n"
    return (
        "You are solving a mathematical problem. Do not invent missing quantities.\n"
        + evidence + "TARGET PROBLEM:\n" + question
        + "\nSolve the target problem independently. Use references only when applicable.\n"
        "Return exactly:\nSOLUTION: <concise derivation>\n"
        "FINAL_ANSWER: <single expression or result>"
    )
