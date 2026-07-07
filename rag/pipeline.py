"""
End-to-end RAG pipeline:
  question -> (optional) retrieve context -> build prompts -> Gemini -> answer
"""

from config.prompts import build_system_prompt, build_user_prompt
from llm.gemini import generate_answer
from rag.retriever import retrieve_context
from embeddings.build_vector import domain_has_index


def answer_question(domain_key: str, mode_key: str, question: str,
                     history: list | None = None) -> dict:
    """
    Returns:
        {
            "answer": str,
            "used_context": bool,
            "context_preview": str | None,
        }
    """
    context = ""
    used_context = False
    if domain_has_index(domain_key):
        context = retrieve_context(domain_key, question)
        used_context = bool(context)

    system_prompt = build_system_prompt(domain_key, mode_key)
    user_prompt = build_user_prompt(question, context)

    answer = generate_answer(system_prompt, user_prompt, history=history)

    return {
        "answer": answer,
        "used_context": used_context,
        "context_preview": context[:500] if context else None,
    }
