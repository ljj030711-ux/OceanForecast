# backend/extensions.py
from flask_sqlalchemy import SQLAlchemy
from celery import Celery
from redis import Redis

# 数据库实例
db = SQLAlchemy()

redis_client = Redis(host='localhost', port=6379, db=0)

celery = Celery('backend')