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
1. Review the reference cases to understand precedent patterns
2. Identify key clinical indicators in the patient note
3. Compare with reference case outcomes
4. Apply standard prior authorization criteria

Classify this request as one of:
- approved: documented medical necessity with supporting clinical evidence
- denied: lacks medical necessity justification or does not meet payer criteria
- needs_more_info: insufficient documentation to make a determination

Provide your classification followed by specific reasoning referencing relevant clinical details.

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
