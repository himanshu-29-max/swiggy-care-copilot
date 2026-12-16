import os
import re

from src.rag import retrieve

# Chosen from the 12 in-scope (min 0.276) vs 3 out-of-scope (max 0.138) top-1 cosine scores in Part D.
MIN_SCORE = 0.25

SYSTEM_PROMPT_PATH = os.path.join("prompts", "system_prompt.md")


def _load_static_sections():
    with open(SYSTEM_PROMPT_PATH, "r", encoding="utf-8") as f:
        return f.read().strip()


def _sanitize_prompt_text(text):
    # Prevent user-supplied text from mimicking prompt section boundaries in mock_llm.
    return re.sub(
        r"\b(Goal|Context|Conversation History|Constraint|Format|Example)\s*:",
        r"\1 -",
        str(text),
    )


def build_prompt(query, chunks, history=None):
    static_text = _load_static_sections()
    goal_part = static_text.split("Constraint:")[0].strip()
    rest_part = "Constraint:" + static_text.split("Constraint:", 1)[1].strip()

    if not chunks:
        context_block = "INSUFFICIENT_CONTEXT: No relevant policy found."
    else:
        lines = []
        for ch in chunks:
            tag = ch.get("id", "POLICY")
            text = _sanitize_prompt_text(ch.get("text", "").strip())
            lines.append(f"[{tag}] {text}")
        context_block = "\n\n".join(lines)

    hist_block = ""
    if history:
        hist_block = f"\n\nConversation History:\n{_sanitize_prompt_text(history.strip())}"

    clean_query = _sanitize_prompt_text(query)
    prompt = (
        f"{goal_part}\n\n"
        f"Context:\n{context_block}{hist_block}\n\n"
        f"{rest_part}\n\n"
        f"User: {clean_query}\n"
        f"Answer:"
    )
    return prompt


def mock_llm(prompt):
    # Deterministic parser: reads only the Context section, never calls any network.
    m = re.search(r"Context:\n(.*?)\n(?:Conversation History:\n.*?\n)?\nConstraint:", prompt, flags=re.DOTALL)
    if not m:
        return "No policy found for this question."

    context_text = m.group(1).strip()
    if not context_text or "INSUFFICIENT_CONTEXT" in context_text:
        return "No policy found for this question."

    # Extract the first tagged chunk: [TAG] body...
    chunk_match = re.search(r"^\[([A-Za-z0-9_-]+)\]\s*(.+?)(?=\n\n\[[A-Za-z0-9_-]+\]|\Z)", context_text, flags=re.DOTALL)
    if not chunk_match:
        return "No policy found for this question."

    tag = chunk_match.group(1).strip()
    body = chunk_match.group(2).strip()

    # Strip markdown policy heading line if present (e.g., "## P01 - Late Delivery Compensation")
    body = re.sub(r"^##\s+P\d+\s*-\s*[^\n]+\n?", "", body).strip()
    body = re.sub(r"\s+", " ", body)

    words = body.split()
    if len(words) > 70:
        body = " ".join(words[:70]).rstrip(".,;:") + "..."

    return f"{body} [{tag}]"


def answer(query, k=3, min_score=MIN_SCORE):
    results = retrieve(query, k=k)
    if not results or results[0]["score"] < min_score:
        prompt = build_prompt(query, [])
        return mock_llm(prompt)
    prompt = build_prompt(query, results)
    return mock_llm(prompt)
