from flasgger import Swagger
from flask import Flask
from flask_cors import CORS

from backend.extension import db, celery, redis_client
from backend.config import Config
from celery.schedules import crontab
from celery.schedules import timedelta
from flask_sqlalchemy import SQLAlchemy

from backend.api import register_blueprints
from backend.config import config
from backend.api.controller.realtime_controller import realtime_bp
from backend.extension import db


def create_app(config_name="default"):
    # 应用工厂函数
    app = Flask(__name__)
    # 选择配置加载
    app.config.from_object(config[config_name])
    # 启用 CORS（允许跨域）
    CORS(app, resources={r"/*": {"origins": "*"}})
    # 绑定 SQLAlchemy
    db.init_app(app)
    # 注册蓝图
    register_blueprints(app)
    # 初始化 Celery
    init_celery(app)
    # ===== 初始化 Flasgger =====
    swagger_config = app.config.get("SWAGGER", {})
    # template 可以单独配置，也可以直接放在 SWAGGER 内
    swagger_template = swagger_config.pop("template", None)
    Swagger(app, config=swagger_config, template=swagger_template)
    return app


def init_celery(app):
    celery.conf.update(
        broker_url=app.config["CELERY_BROKER_URL"],
        result_backend=app.config["CELERY_RESULT_BACKEND"],
        timezone='Asia/Shanghai',
        # 如果使用本地时区，通常设置为 False
        enable_utc=False,
        # 告诉 Celery Worker 和 Beat 在哪里找到任务
        # 这里指定了你的任务模块的完整路径
        imports=('backend.tasks.scheduled_tasks',),
        # 定时任务配置
        beat_schedule={
            # 每天凌晨 2 点下载 ERA5 数据
            'download-era5-daily': {
                'task': 'backend.tasks.scheduled_tasks.download_era5_data',
                'schedule': timedelta(minutes=1),  # 间隔1min用于测试
                # 'schedule': crontab(hour=2, minute=0),
            }
        }
    )

    # 这里延后导入，确保 Celery 已配置好再注册任务
    import backend.tasks.scheduled_tasks
    return celery
