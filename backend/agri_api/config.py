import os


class Config:
    @staticmethod
    def from_env():
        return {
            "DEBUG": os.getenv("FLASK_DEBUG", "false").lower() == "true",
            "API_PREFIX": os.getenv("API_PREFIX", "/api"),
            "CORS_ORIGINS": os.getenv("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000"),
            "GEMINI_API_KEY": os.getenv("GEMINI_API_KEY", ""),
            "GEMINI_MODEL": os.getenv("GEMINI_MODEL", "gemini-2.0-flash"),
            "OPENWEATHER_API_KEY": os.getenv("OPENWEATHER_API_KEY", ""),
            "PLANT_MODEL_PATH": os.getenv("PLANT_MODEL_PATH", "models/plant_health_model.h5"),
            "MEDIA_MODEL_PATH": os.getenv("MEDIA_MODEL_PATH", "models/best.pt"),
            "PLANT_MODEL_BLOB": os.getenv("PLANT_MODEL_BLOB", "models/plant_health_model.h5"),
            "MEDIA_MODEL_BLOB": os.getenv("MEDIA_MODEL_BLOB", "models/best.pt"),
            "PLANT_MIN_CONFIDENCE": float(os.getenv("PLANT_MIN_CONFIDENCE", "35")),
            "MAX_CONTENT_LENGTH": int(os.getenv("MAX_CONTENT_LENGTH", str(25 * 1024 * 1024))),
        }

    @staticmethod
    def cors_origins_list(origins_csv: str):
        return [origin.strip() for origin in origins_csv.split(",") if origin.strip()]
