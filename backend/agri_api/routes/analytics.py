from flask import Blueprint, jsonify

from agri_api.services.analytics_service import get_analytics_summary

analytics_bp = Blueprint("analytics", __name__)


@analytics_bp.get("/analytics/summary")
def analytics_summary_route():
    return jsonify(get_analytics_summary())
