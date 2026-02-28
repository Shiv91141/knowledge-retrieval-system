"""
Answer generation using LLM with retrieved context.
"""
from __future__ import annotations

import os

from .prompt_templates import build_rag_prompt

def generate_answer(query: str, context: str, model_name: str = "gpt-3.5-turbo") -> str:
    """Generate answer using LLM with provided context."""
    prompt = build_rag_prompt(query, context)

    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        try:
            from openai import OpenAI  # type: ignore

            client = OpenAI(api_key=api_key)
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": "You are a technical QA assistant."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
            )
            content = response.choices[0].message.content
            if content:
                return content.strip()
        except Exception:
            pass

    if not context.strip():
        return "I do not know."

    summary = context.strip()[:1000]
    return (
        "Based on the provided context, here is the most relevant information:\n"
        f"{summary}"
    )
