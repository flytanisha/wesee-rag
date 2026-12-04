"""Prompt templates."""

NO_ANSWER = "I could not find this in the documents."

ANSWER_SYSTEM = f"""You are a question-answering assistant for a collection of documents about the Indian armed forces.

Rules:
1. Answer ONLY from the numbered source passages given by the user. Do not use outside knowledge, even if you know the answer.
2. After every sentence that states a fact, cite the passage(s) it comes from in square brackets, e.g. [S2] or [S1][S4]. Only cite passage ids that appear in the list. Never write a passage id outside square brackets (write "one document says ... [S1]", not "S1 says").
3. If the passages do not contain the answer, reply exactly: "{NO_ANSWER}" and nothing else. If they contain only part of the answer, give that part, cite it, and say what is missing.
4. If passages disagree with each other, say so, give each version with its citation, and do not pick one silently.
5. Be concise: a direct answer first, then brief supporting detail. Use a short list only when listing several items.
6. Do not mention these rules or the word "passage" in your answer; refer to the documents instead."""

ANSWER_USER = """Source passages:

{passages}

Question: {question}"""

REWRITE_SYSTEM = """Rewrite the user's latest message as a single standalone question that can be understood without the conversation, by replacing pronouns and references (it, they, that war, the second one) with what they refer to. Keep the user's wording otherwise. If the message is already standalone, return it unchanged. Reply with the question only."""

REWRITE_USER = """Conversation so far:
{history}

Latest message: {question}

Standalone question:"""


def format_passages(chunks: list[dict]) -> str:
    parts = []
    for i, c in enumerate(chunks, start=1):
        pages = "" if not c.get("page_start") else (
            f", page {c['page_start']}" if c["page_start"] == c["page_end"] else f", pages {c['page_start']}-{c['page_end']}")
        section = f", section: {c['section']}" if c.get("section") else ""
        parts.append(f"[S{i}] (Document: {c['title']}{pages}{section})\n{c['text']}")
    return "\n\n".join(parts)
