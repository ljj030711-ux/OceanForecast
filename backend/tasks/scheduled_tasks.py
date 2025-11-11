# backend.tasks.scheduled_tasks.py
from backend.extension import celery
from datetime import datetime


@celery.task(name="backend.tasks.scheduled_tasks.download_era5_data")
def download_era5_data():
    """
    下载 ERA5 数据
    """
    from backend.api.service.era5_service import ERA5Downloader
    print("📦 正在下载 ERA5 数据 ...")
    downloader = ERA5Downloader()
    data_path = downloader.download()

    # TODO 待完善功能
    # from api.service.data_service import update_data_source_status, process_new_data
    # # 下载最新数据
    # data_path = downloader.download(
    #     date=today,
    #     variables=['wind', 'wave', 'temperature', 'salinity']
    # )
    #
    # # 更新数据库记录
    # update_data_source_status(source='ERA5', last_download=today)
    #
    # # 触发数据处理（异步）
    # process_new_data.delay(data_path)

    return f"下载完成，保存在 {data_path}"
