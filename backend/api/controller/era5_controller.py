from flask import Blueprint
from backend.tasks.scheduled_tasks import download_era5_data
from backend.common.result.Result import Result

era5_bp = Blueprint('era5', __name__)

@era5_bp.route('/test-download', methods=['GET'])
def test_download():
    """手动触发下载"""
    download_era5_data()
    return Result.success('era5手动下载测试成功')