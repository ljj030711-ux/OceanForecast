from backend.api.controller.realtime_controller import realtime_bp
from backend.api.controller.era5_controller import era5_bp

def register_blueprints(app):
    """统一注册蓝图"""
    app.register_blueprint(realtime_bp,  url_prefix="/api/forecast/realtime")
    app.register_blueprint(era5_bp, url_prefix="/api/era5")