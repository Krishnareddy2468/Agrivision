import os


class Config:
    DEBUG = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    API_PREFIX = os.getenv("API_PREFIX", "/api")

    CORS_ORIGINS = os.getenv("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")

    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
    GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

    OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY", "")

    PLANT_MODEL_PATH = os.getenv("PLANT_MODEL_PATH", "models/plant_health_model.h5")
    MEDIA_MODEL_PATH = os.getenv("MEDIA_MODEL_PATH", "models/best.pt")

    MAX_CONTENT_LENGTH = int(os.getenv("MAX_CONTENT_LENGTH", str(25 * 1024 * 1024)))


    @staticmethod
    def cors_origins_list():
        return [origin.strip() for origin in Config.CORS_ORIGINS.split(",") if origin.strip()]
