from __future__ import annotations

from typing import Any

from agri_api.constants import AGRICULTURE_KEYWORDS

_chat_model: Any = None


def is_agriculture_query(message: str) -> bool:
    message_lower = message.lower()
    return any(keyword in message_lower for keyword in AGRICULTURE_KEYWORDS)


def load_chat_model(api_key: str, model_name: str):
    global _chat_model
    if _chat_model is not None:
        return _chat_model

    if not api_key:
        raise ValueError("GEMINI_API_KEY is not configured")

    import google.generativeai as genai

    genai.configure(api_key=api_key)
    _chat_model = genai.GenerativeModel(model_name)
    return _chat_model


def ask_chatbot(message: str, api_key: str, model_name: str) -> str:
    if not is_agriculture_query(message):
        return "I'm here to discuss agriculture topics. Please ask about farming, crops, soil, or related subjects."

    model = load_chat_model(api_key, model_name)
    response = model.generate_content(message)
    response_text = (response.text or "").strip()

    lines = [line.strip() for line in response_text.split("\n") if line.strip()]
    if len(lines) > 4:
        return " ".join(lines[:4])

    return response_text or "No response from chatbot."
