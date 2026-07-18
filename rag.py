from config import SYSTEM_PROMPT


def build_context_block(matches: list) -> str:
    """Convert retrieved matches into a readable context block."""

    if not matches:
        return "No documents retrieved."

    lines = []

    for i, match in enumerate(matches, start=1):
        lines.append(
            f"Source {i}: {match['source']}\n"
            f"Relevance: {match['similarity']:.2f}\n"
            f"{match['document']}"
        )

    return "\n\n".join(lines)


def build_messages(question: str, matches: list, history: list) -> list:
    """Build chat messages for the LLM."""

    context_block = build_context_block(matches)

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        }
    ]

    messages.extend(history)

    messages.append(
        {
            "role": "user",
            "content": (
                f"Context:\n{context_block}\n\n"
                f"Question:\n{question}"
            ),
        }
    )

    return messages


# ---------------- SELF TEST ---------------- #

if __name__ == "__main__":

    fake_matches = [
        {
            "document": "Refunds take 5 business days.",
            "source": "faq.txt",
            "similarity": 0.81,
        },
        {
            "document": "Support is open Monday to Friday.",
            "source": "faq.txt",
            "similarity": 0.44,
        },
    ]

    msgs = build_messages(
        "How long for a refund?",
        fake_matches,
        history=[],
    )

    for msg in msgs:
        print(f"--- {msg['role']} ---")
        print(msg["content"])
        print()
        