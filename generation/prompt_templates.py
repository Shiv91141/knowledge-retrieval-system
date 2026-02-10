"""
RAG prompt templates for answer generation.
"""

RAG_SYSTEM_PROMPT = """
You are a helpful assistant that answers questions based on provided context.
"""


def build_rag_prompt(query: str, context: str) -> str:
    """Build a RAG prompt with query and retrieved context."""
    pass


def build_generator_prompt(query: str, retrieved_docs: list[str]) -> str:
    """Build generator prompt from query and retrieved documents."""
    pass
