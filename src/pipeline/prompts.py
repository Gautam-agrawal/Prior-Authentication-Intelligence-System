ZERO_SHOT_TEMPLATE = """You are a prior authorization specialist reviewing clinical documentation.

Clinical Note:
{clinical_note}

Based solely on the clinical note above, classify the prior authorization request as one of:
- approved: clear medical necessity, meets standard criteria
- denied: insufficient medical necessity or does not meet criteria
- needs_more_info: additional documentation required

Respond with exactly one label followed by a brief justification.

Classification:"""


RAG_TEMPLATE = """You are a prior authorization specialist reviewing clinical documentation.

Similar resolved cases for reference:
{retrieved_cases}

Current Clinical Note:
{clinical_note}

Based on the clinical note and the similar resolved cases above, classify the prior authorization request as one of:
- approved: clear medical necessity, meets standard criteria
- denied: insufficient medical necessity or does not meet criteria
- needs_more_info: additional documentation required

Respond with exactly one label followed by a brief justification.

Classification:"""


RAG_DETAILED_TEMPLATE = """You are a senior prior authorization specialist reviewing clinical documentation.

Reference Cases (sorted by relevance):
{retrieved_cases}

Patient Clinical Note:
{clinical_note}

Instructions:
1. Review the reference cases to identify precedent patterns and outcome drivers
2. Extract key clinical indicators from the patient note (diagnosis, severity, prior treatments, functional impact)
3. Map the patient's presentation to the most similar reference case outcomes
4. Apply CMS and standard payer criteria for medical necessity

Classify this request as exactly one of:
- approved: clear medical necessity with objective clinical evidence matching approval precedents
- denied: lacks sufficient medical necessity justification, criteria unmet, or conservative alternatives not exhausted
- needs_more_info: clinical picture is incomplete or ambiguous — specify what additional documentation is required

Output your classification label first, then provide reasoning that explicitly references specific clinical details from the note.

Classification:"""


PROMPT_CONFIGS = {
    "zero_shot": ZERO_SHOT_TEMPLATE,
    "rag_basic": RAG_TEMPLATE,
    "rag_detailed": RAG_DETAILED_TEMPLATE,
}


def format_retrieved_cases(cases: list[dict]) -> str:
    if not cases:
        return "No similar cases found."

    lines = []
    for i, case in enumerate(cases, 1):
        lines.append(f"Case {i} (similarity: {case.get('similarity_score', 0):.3f}):")
        lines.append(f"  Specialty: {case.get('medical_specialty', 'Unknown')}")
        lines.append(f"  Description: {case.get('description', '')}")
        lines.append(f"  Outcome: {case.get('prior_auth_outcome', 'Unknown')}")
        lines.append("")

    return "\n".join(lines)
