from flask import Blueprint, current_app, jsonify, request

from agri_api.services.chat_service import ask_chatbot

chat_bp = Blueprint("chat", __name__)


@chat_bp.post("/chat")
def chat_route():
    data = request.get_json(silent=True) or {}
    message = (data.get("message") or "").strip()
    if not message:
        return jsonify({"error": "No message provided"}), 400

    try:
        response = ask_chatbot(
            message,
            current_app.config["GEMINI_API_KEY"],
            current_app.config["GEMINI_MODEL"],
        )
        return jsonify({"response": response})
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 500
    except Exception as exc:
        return jsonify({"error": f"Chatbot failed: {exc}"}), 500
