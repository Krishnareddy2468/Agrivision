from flask import Flask
from flask_cors import CORS

from agri_api.config import Config
from agri_api.routes.analytics import analytics_bp
from agri_api.routes.chat import chat_bp
from agri_api.routes.health import health_bp
from agri_api.routes.predict import predict_bp
from agri_api.routes.weather import weather_bp


def create_app(config_class=Config):
    app = Flask(__name__)
    app.config.from_mapping(config_class.from_env())

    CORS(
        app,
        resources={r"/*": {"origins": config_class.cors_origins_list(app.config["CORS_ORIGINS"])}},
    )

    api_prefix = app.config["API_PREFIX"]
    app.register_blueprint(health_bp, url_prefix=api_prefix)
    app.register_blueprint(predict_bp, url_prefix=api_prefix)
    app.register_blueprint(chat_bp, url_prefix=api_prefix)
    app.register_blueprint(weather_bp, url_prefix=api_prefix)
    app.register_blueprint(analytics_bp, url_prefix=api_prefix)

    return app
