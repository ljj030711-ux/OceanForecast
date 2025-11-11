import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
import matplotlib.ticker as mticker
import os
import base64
import io
from typing import List, Tuple, Dict, Optional
import matplotlib.colors as mcolors


def draw_mae_comparison(
        npz_path: str,
        time_idx: List[int] = [0, 2, 5],
        output_dir: str = r"D:\Code\Python\oceanSTforecast\backend\resources\image",
        lon_min: float = 111.5,  # 你的区域
        lon_max: float = 119.25,  # 你的区域
        lat_min: float = 13.25,  # 你的区域
        lat_max: float = 21.0,  # 你的区域
        nx: int = 32,
        ny: int = 32,
        cmap: str = "viridis",
        vmin: float = None,
        vmax: float = None,
        percentiles: Tuple[float, float] = (1, 99),
        figsize: Tuple[float, float] = (14, 7),
        font: str = "Times New Roman",
        draw_gridlines: bool = True,
        use_gridliner_labels: bool = True,
        add_coastline: bool = True,
        add_borders: bool = True,
        output_basename: str = "mae_compare_map",
        coastline_resolution: str = '10m',  # 使用更高分辨率
        grid_interval: float = 2.0,  # 调整为2度间隔
        coastline_color: str = 'red',  # 使用更明显的颜色
        coastline_width: float = 1.2  # 增加线宽
) -> Dict[str, List[str]]:
    """
    绘制多个模型的MAE空间分布对比图
    返回base64编码的图像列表
    """

    # ============ 样式配置 ============
    plt.rcParams["font.family"] = font
    os.makedirs(output_dir, exist_ok=True)

    # 创建自定义的蓝绿色渐变colormap
    colors = ['#e0f3f8', '#abd9e9', '#74add1', '#4575b4', '#313695']  # 蓝色系
    cmap_blue_green = mcolors.LinearSegmentedColormap.from_list("blue_green", colors)

    # ============ 数据读取和MAE计算 ============
    d = np.load(npz_path)

    # 获取数据
    era5 = d['era5']  # 真实值
    simvp = d['simvp']  # SimVP预测
    convlstm = d['convlstm'] # ConvLSTM预测
    persistent = d['persistent']  # 持续性预测

    # 计算MAE (mean absolute error)
    # 形状: (time_steps, 2, 32, 32) -> 在通道维度取平均 -> (time_steps, 32, 32)
    mae_simvp = np.mean(np.abs(simvp - era5), axis=1)
    mae_convlstm = np.mean(np.abs(convlstm - era5), axis=1)
    mae_persistent = np.mean(np.abs(persistent - era5), axis=1)

    # 创建模型数据列表
    models_mae = [mae_simvp, mae_convlstm,mae_persistent]
    model_names = ["SimVP", "ConvLSTM","persistence"]

    # 验证时间索引
    for t in time_idx:
        assert 0 <= t < mae_simvp.shape[0], f"时间索引 {t} 越界，最大索引为 {mae_simvp.shape[0] - 1}"

    # ============ 经纬度网格 ============
    lon = np.linspace(lon_min, lon_max, nx)
    lat = np.linspace(lat_min, lat_max, ny)
    lon2d, lat2d = np.meshgrid(lon, lat)

    # ============ 色标范围 ============
    if vmin is None or vmax is None:
        # 合并所有模型的MAE数据来计算统一色标范围
        all_mae = np.concatenate([mae_simvp[time_idx], mae_convlstm[time_idx],mae_persistent[time_idx]], axis=0)
        vmin = np.nanpercentile(all_mae, percentiles[0])
        vmax = np.nanpercentile(all_mae, percentiles[1])

    # ============ 绘图函数 ============
    def plot_mae_to_base64(mae_data: np.ndarray, title: str = "") -> str:
        """
        绘制单个MAE图并返回base64字符串
        """
        fig = plt.figure(figsize=(6, 5))
        ax = plt.subplot(1, 1, 1, projection=ccrs.PlateCarree())

        # 设置地图范围
        ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())

        # 先添加地理特征（确保在底层）
        if add_coastline:
            # 使用更高分辨率的海岸线数据
            ax.add_feature(cfeature.COASTLINE.with_scale(coastline_resolution),
                           linewidth=coastline_width, edgecolor=coastline_color, zorder=2)
            # 添加陆地特征以增强可见性
            ax.add_feature(cfeature.LAND.with_scale(coastline_resolution),
                           facecolor='lightgray', edgecolor='black', zorder=1)

        if add_borders:
            ax.add_feature(cfeature.BORDERS.with_scale(coastline_resolution),
                           linewidth=0.5, edgecolor='gray', zorder=2)

        # 然后绘制MAE空间分布（在底层之上）
        im = ax.pcolormesh(lon2d, lat2d, mae_data,
                           transform=ccrs.PlateCarree(),
                           cmap=cmap_blue_green, vmin=vmin, vmax=vmax,
                           shading="auto", zorder=0)  # 降低zorder确保海岸线在上

        # 添加网格线和经纬度标签
        if draw_gridlines:
            gl = ax.gridlines(
                crs=ccrs.PlateCarree(),
                draw_labels=use_gridliner_labels,
                linewidth=0.5,
                color='gray',
                alpha=0.7,
                linestyle='--',
                zorder=3  # 确保网格线在顶层
            )
            gl.top_labels = False
            gl.right_labels = False
            gl.xformatter = LONGITUDE_FORMATTER
            gl.yformatter = LATITUDE_FORMATTER
            gl.xlabel_style = {'size': 8}
            gl.ylabel_style = {'size': 8}

            # 设置网格线间隔
            lon_interval = grid_interval
            lat_interval = grid_interval

            # 计算合适的刻度位置
            lon_ticks = np.arange(np.floor(lon_min / lon_interval) * lon_interval,
                                  np.ceil(lon_max / lon_interval) * lon_interval,
                                  lon_interval)
            lat_ticks = np.arange(np.floor(lat_min / lat_interval) * lat_interval,
                                  np.ceil(lat_max / lat_interval) * lat_interval,
                                  lat_interval)

            # 确保刻度在范围内
            lon_ticks = lon_ticks[(lon_ticks >= lon_min) & (lon_ticks <= lon_max)]
            lat_ticks = lat_ticks[(lat_ticks >= lat_min) & (lat_ticks <= lat_max)]

            gl.xlocator = mticker.FixedLocator(lon_ticks)
            gl.ylocator = mticker.FixedLocator(lat_ticks)

        # 设置标题
        ax.set_title(title, fontsize=12, pad=10)

        # 添加颜色条
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label("MAE", fontsize=10)

        # 转换为base64
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", dpi=300)
        plt.close(fig)
        buf.seek(0)
        return base64.b64encode(buf.read()).decode("utf-8")

    # ============ 生成所有图像 ============
    results = {}

    # 为每个模型生成MAE图像
    for model_name, mae_data in zip(model_names, models_mae):
        model_images = []
        for t in time_idx:
            title = f"{model_name} MAE"
            mae_at_t = mae_data[t]  # 获取该时间步的MAE数据
            img_base64 = plot_mae_to_base64(mae_at_t, title)
            model_images.append(img_base64)

        results[f"{model_name}_mae_list"] = model_images

    # ============ 保存组合图像 ============
    def save_combined_figure():
        """保存所有模型和时间步的组合图像"""
        n_models = len(models_mae)
        n_times = len(time_idx)

        fig, axes = plt.subplots(n_models, n_times,
                                 figsize=(4 * n_times, 3 * n_models),
                                 subplot_kw={'projection': ccrs.PlateCarree()})

        # 处理单行或单列的情况
        if n_models == 1:
            axes = axes.reshape(1, -1)
        if n_times == 1:
            axes = axes.reshape(-1, 1)

        # 绘制所有子图
        for i, (model_name, mae_data) in enumerate(zip(model_names, models_mae)):
            for j, t in enumerate(time_idx):
                ax = axes[i, j]
                ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())

                # 先添加地理特征
                if add_coastline:
                    ax.add_feature(cfeature.COASTLINE.with_scale(coastline_resolution),
                                   linewidth=coastline_width, edgecolor=coastline_color, zorder=2)
                    # 添加陆地特征
                    ax.add_feature(cfeature.LAND.with_scale(coastline_resolution),
                                   facecolor='lightgray', edgecolor='black', zorder=1)

                if add_borders:
                    ax.add_feature(cfeature.BORDERS.with_scale(coastline_resolution),
                                   linewidth=0.3, edgecolor='gray', zorder=2)

                # 然后绘制MAE数据
                mae_at_t = mae_data[t]
                im = ax.pcolormesh(lon2d, lat2d, mae_at_t,
                                   transform=ccrs.PlateCarree(),
                                   cmap=cmap_blue_green, vmin=vmin, vmax=vmax,
                                   shading="auto", zorder=0)

                # 添加网格线和经纬度标签
                if draw_gridlines:
                    gl = ax.gridlines(
                        crs=ccrs.PlateCarree(),
                        draw_labels=use_gridliner_labels,
                        linewidth=0.5,
                        color='gray',
                        alpha=0.7,
                        linestyle='--',
                        zorder=3
                    )
                    gl.top_labels = False
                    gl.right_labels = False
                    gl.xformatter = LONGITUDE_FORMATTER
                    gl.yformatter = LATITUDE_FORMATTER
                    gl.xlabel_style = {'size': 8}
                    gl.ylabel_style = {'size': 8}

                    # 设置网格线间隔
                    lon_interval = grid_interval
                    lat_interval = grid_interval

                    # 计算合适的刻度位置
                    lon_ticks = np.arange(np.floor(lon_min / lon_interval) * lon_interval,
                                          np.ceil(lon_max / lon_interval) * lon_interval,
                                          lon_interval)
                    lat_ticks = np.arange(np.floor(lat_min / lat_interval) * lat_interval,
                                          np.ceil(lat_max / lat_interval) * lat_interval,
                                          lat_interval)

                    # 确保刻度在范围内
                    lon_ticks = lon_ticks[(lon_ticks >= lon_min) & (lon_ticks <= lon_max)]
                    lat_ticks = lat_ticks[(lat_ticks >= lat_min) & (lat_ticks <= lat_max)]

                    gl.xlocator = mticker.FixedLocator(lon_ticks)
                    gl.ylocator = mticker.FixedLocator(lat_ticks)

                # 设置标题
                if i == 0:
                    ax.set_title(f'T+{t}h', fontsize=11)
                if j == 0:
                    ax.set_ylabel(model_name, fontsize=11)

        # 添加颜色条
        plt.tight_layout()
        cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
        cbar = fig.colorbar(im, cax=cbar_ax)
        cbar.set_label('MAE', fontsize=12)

        # 保存图像
        output_path = os.path.join(output_dir, f"{output_basename}.png")
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✅ 组合图像已保存: {output_path}")

    # # 保存组合图像
    # save_combined_figure()

    return results


# 使用示例
if __name__ == "__main__":
    npz_file = r"D:\Code\Python\oceanSTforecast\backend\resources\data\npz\south_ocean_mae_compare_2024-11-26.npz"

    results = draw_mae_comparison(
        npz_path=npz_file,
        time_idx=[0, 6],  # 选择的时间步
        output_dir=r"D:\Code\Python\oceanSTforecast\backend\resources\image",
        coastline_resolution='10m',  # 使用10米分辨率的海岸线
        grid_interval=2.0,  # 每2度一条网格线
        coastline_color='red',  # 使用红色海岸线
        coastline_width=1.2,  # 增加线宽
        output_basename="south_china_sea_mae_comparison"
    )

    print("✅ MAE对比图生成完成！")
    print(f"SimVP MAE图像数量: {len(results.get('simvp_mae_list', []))}")
    print(f"Persistence MAE图像数量: {len(results.get('persistence_mae_list', []))}")