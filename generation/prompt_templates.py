"""
RAG prompt templates for answer generation.
"""

RAG_SYSTEM_PROMPT = """
You are a helpful assistant that answers questions based strictly on the provided context.
If the answer is not in the context, say you do not know.
"""


def build_rag_prompt(query: str, context: str) -> str:
    """Build a RAG prompt with query and retrieved context."""
    return (
        f"{RAG_SYSTEM_PROMPT.strip()}\n\n"
        f"Context:\n{context.strip()}\n\n"
        f"Question:\n{query.strip()}\n\n"
        "Answer with concise, actionable steps when relevant."
    )


def build_generator_prompt(query: str, retrieved_docs: list[str]) -> str:
    """Build generator prompt from query and retrieved documents."""
    context = "\n\n".join(doc.strip() for doc in retrieved_docs if doc.strip())
    return build_rag_prompt(query, context)
