# backend.api.service.era5_service.py
from datetime import datetime, timedelta
import cdsapi
import os

class ERA5Downloader:
    def __init__(self):
        # 初始化 CDS API 客户端
        self.client = cdsapi.Client()
        # 本地nc文件下载路径
        self.output_dir = r"D:\Code\Python\oceanSTforecast\backend\resources\data\nc"
        os.makedirs(self.output_dir, exist_ok=True)

    def get_latest_available_date(self, min_offset_days: int = 3, max_offset_days: int = 10) -> datetime:
        """
        返回 ERA5 数据可下载的最新日期（UTC 时间）
        动态检测最近可用数据，避免固定延迟导致下载失败
        """
        for offset in range(min_offset_days, max_offset_days + 1):
            candidate_date = datetime.utcnow() - timedelta(days=offset)
            if self.check_data_available(candidate_date):
                return candidate_date
        raise ValueError(f"❌ 最近 {max_offset_days} 天内没有可用 ERA5 数据")

    def check_data_available(self, date: datetime) -> bool:
        """
        尝试请求 ERA5 API 的部分元数据，检查数据是否可用
        返回 True 或 False，并删除临时文件
        """
        dataset = "reanalysis-era5-single-levels"
        tmp_file = os.path.join(self.output_dir, "tmp_check.nc")
        request = {
            'product_type': 'reanalysis',
            'variable': ['10m_u_component_of_wind'],  # 测试用最少变量
            'year': str(date.year),
            'month': f"{date.month:02d}",
            'day': f"{date.day:02d}",
            'time': ['00:00'],
            "area": [37, 115, 29, 123],
            'format': 'netcdf'
        }
        try:
            self.client.retrieve(dataset, request, tmp_file)
            return True
        except Exception:
            return False
        finally:
            # 删除临时文件，如果存在
            if os.path.exists(tmp_file):
                os.remove(tmp_file)

    def download(self):
        """
        下载最新可用 ERA5 数据
        """
        # 获取最新可用日期
        date = self.get_latest_available_date()
        print(f"📅 尝试下载的 ERA5 日期: {date.strftime('%Y-%m-%d %H:%M')}")

            dataset = "reanalysis-era5-single-levels"
        request = {
            'product_type': 'reanalysis',
            'variable': [
                '10m_u_component_of_wind',
                '10m_v_component_of_wind',
            ],
            'year': str(date.year),
            'month': f'{date.month:02d}',
            'day': f'{date.day:02d}',
            'time': [f'{h:02d}:00' for h in range(24)],
            "area": [37, 115, 29, 123],
            'format': 'netcdf'
        }

        output_file = os.path.join(self.output_dir, f"era5_{date.strftime('%Y%m%d')}.nc")

        print(f"📥 开始下载 ERA5 数据到: {output_file}")
        try:
            self.client.retrieve(dataset, request, output_file)
            print(f"✅ ERA5 数据下载成功: {output_file}")
            return output_file
        except Exception as e:
            print(f"❌ ERA5 数据下载失败: {e}")
            raise
