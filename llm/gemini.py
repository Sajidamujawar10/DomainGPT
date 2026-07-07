"""
Thin wrapper around google-generativeai (Gemini API).
"""

import os
import streamlit as st
import google.generativeai as genai

from config.config import GEMINI_MODEL, GEMINI_MODEL_FALLBACK


def _get_api_key() -> str | None:
    """
    Look for the API key in environment variables first (this is how
    Hugging Face Spaces injects Secrets), then fall back to Streamlit's
    secrets.toml file for local development.
    """
    env_key = os.environ.get("GEMINI_API_KEY")
    if env_key:
        return env_key

    # Only touch st.secrets if a secrets.toml file actually exists locally,
    # to avoid Streamlit's noisy "No secrets files found" warning on
    # platforms (like HF Spaces) that don't use a secrets.toml file.
    secrets_paths = [
        os.path.join(os.getcwd(), ".streamlit", "secrets.toml"),
        os.path.expanduser("~/.streamlit/secrets.toml"),
    ]
    if any(os.path.exists(p) for p in secrets_paths):
        try:
            if "GEMINI_API_KEY" in st.secrets:
                return st.secrets["GEMINI_API_KEY"]
        except Exception:
            pass

    return None


def is_configured() -> bool:
    return bool(_get_api_key())


@st.cache_resource(show_spinner=False)
def _get_model(model_name: str):
    api_key = _get_api_key()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add it to Streamlit secrets "
            "(Settings → Secrets on Hugging Face Spaces) or as an "
            "environment variable."
        )
    genai.configure(api_key=api_key)
    return genai.GenerativeModel(model_name)


def generate_answer(system_prompt: str, user_prompt: str, history: list | None = None,
                     temperature: float = 0.4) -> str:
    """
    Call Gemini with a system prompt + user prompt (+ optional prior turns).
    `history` is a list of {"role": "user"/"model", "content": str} dicts.
    Returns the generated text, or a friendly error message on failure.
    """
    generation_config = {
        "temperature": temperature,
        "top_p": 0.95,
        "max_output_tokens": 2048,
    }

    convo_turns = []
    if history:
        for turn in history[-6:]:  # keep last 6 turns for context window sanity
            role = "user" if turn["role"] == "user" else "model"
            convo_turns.append({"role": role, "parts": [turn["content"]]})

    full_prompt = f"{system_prompt}\n\n{user_prompt}"

    for model_name in (GEMINI_MODEL, GEMINI_MODEL_FALLBACK):
        try:
            model = _get_model(model_name)
            chat = model.start_chat(history=convo_turns)
            response = chat.send_message(full_prompt, generation_config=generation_config)
            return response.text
        except Exception as e:
            last_error = e
            continue

    return (
        "⚠️ I couldn't reach Gemini right now.\n\n"
        f"Details: `{last_error}`\n\n"
        "Please check that `GEMINI_API_KEY` is set correctly in your "
        "Space's secrets, and that you have available quota."
    )
