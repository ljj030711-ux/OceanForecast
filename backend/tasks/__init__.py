# backend.tasks._init_.py
"""
Celery 定时任务模块
"""
from .scheduled_tasks import download_era5_data

__all__ = ['download_era5_data']