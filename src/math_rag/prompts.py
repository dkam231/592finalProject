"""Build the shared math-answer prompt for No-RAG and retrieval runs.

The answer contract requests a derivation and a FINAL_ANSWER line. Retrieval
adds labeled reference passages without adding dataset gold answers.
"""
PROMPT_VERSION = "math-answer-v1"
RESEARCH_PROMPT_VERSION = "math-evidence-v1"
RELEVANT_PROMPT_VERSION = "math-evidence-optional-v1"


def format_research_evidence(documents):
    lines = []
    for index, document in enumerate(documents, 1):
        body = document.get("statement") or document["text"]
        if body.startswith("TITLE: ") and "\nTYPE: " in body:
            body = body.split("\nTYPE: ", 1)[1].split("\n", 1)[1]
        kind = "Relevant proof passage" if document.get("type") == "proof" else "Theorem statement"
        lines.append(f"[D{index}]\nTitle: {document.get('title') or 'Untitled'}\n{kind}: {body}")
        if document.get("proof_passage"):
            lines[-1] += f"\nRelevant proof passage: {document['proof_passage']}"
    return "\n\n".join(lines)


def build_research_prompt(question, documents):
    evidence = format_research_evidence(documents)
    return (
        f"REFERENCE MATERIAL\n\n{evidence}\n\nTARGET PROBLEM\n{question}\n\nINSTRUCTIONS\n\n"
        "Use retrieved mathematical knowledge only when applicable. Verify the assumptions of each "
        "theorem against the problem. Do not invent missing quantities or constraints. Do not assume "
        "retrieved text solves the target problem. If essential information is missing, identify it "
        "and include one concise clarification question in the derivation. If the premises "
        "contradict each other, explain which conditions conflict.\n"
        "Return exactly:\nSOLUTION: <concise derivation or specific issue>\n"
        "FINAL_ANSWER: <single expression or result, or UNDERSPECIFIED or CONTRADICTION if applicable>"
    )


def build_relevant_prompt(question, documents):
    evidence = format_research_evidence(documents)
    return (
        f"TARGET PROBLEM:\n{question}\n\nOPTIONAL REFERENCE MATERIAL\n{evidence}\n\n"
        "Solve the target problem independently using the information in the question and your "
        "mathematical knowledge. Use a reference only if its assumptions apply and it helps the "
        "derivation. If none applies, continue solving independently. Judge whether information "
        "is missing from the target problem using the question itself.\n"
        "Return exactly:\nSOLUTION: <concise derivation>\n"
        "FINAL_ANSWER: <single expression or result>"
    )


def expansion_prompt(question):
    return (
        "List up to six short mathematical concepts, named theorems, identities, or techniques "
        "that could retrieve useful reference material for this problem. Return only a comma-separated "
        "list. Do not solve the problem, propose an answer, or assume missing values.\n\n" + question
    )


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
