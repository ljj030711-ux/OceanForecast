import os


class Config:
    SECRET_KEY = os.environ.get('SECRET_KEY','dev_key')
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    # Redis
    REDIS_URL = "redis://localhost:6379/0"

    # Celery 配置
    CELERY_BROKER_URL = REDIS_URL
    CELERY_RESULT_BACKEND = "redis://localhost:6379/1"

    # ===== Flasgger 配置 =====
    SWAGGER = {
        "headers": [],
        "specs": [
            {
                "endpoint": "apispec",
                "route": "/apispec.json",
                "rule_filter": lambda rule: True,  # 生成所有路由
                "model_filter": lambda tag: True,
            }
        ],
        "static_url_path": "/flasgger_static",
        "swagger_ui": True,
        "specs_route": "/docs/"
    }


class DevelopmentConfig(Config):
    SQLALCHEMY_DATABASE_URI = "mysql+pymysql://root:112629@192.168.102.20:3306/oceanforecast"


class TestingConfig(Config):
    SQLALCHEMY_DATABASE_URI = "mysql+pymysql://root:123456@localhost:3306/test_database"


class ProductionConfig(Config):
    SQLALCHEMY_DATABASE_URI = "mysql+pymysql://root:123456@localhost:3306/product_database"


config = {
    "development": DevelopmentConfig,
    "testing": TestingConfig,
    "production": ProductionConfig,
    "default": DevelopmentConfig
}