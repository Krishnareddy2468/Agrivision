"""Backward-compatible entrypoint.

Use `python run.py` for the structured Flask API.
"""

from run import app


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=app.config["DEBUG"])
