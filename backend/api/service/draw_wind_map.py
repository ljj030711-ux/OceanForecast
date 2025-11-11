# # === 修改下面四类可配常量（即可运行区） =====================================
# NPZ_PATH     = r"D:\Code\Python\oceanSTforecast\backend\resources\data\npz\persistence_result_20251014_152616.npz"         # <- 改成你的 npz 文件路径
# SAMPLE_INDEX = 0                        # 选第几个样本（针对 batch 维度）
# TIME_IDX     = [0, 2, 5]                # 对应 T=1st, 3rd, 6th hour
#
# # 行标题与数据键映射（上=ERA5=targets，下=Persistence=predictions）
# ROW1_LABEL, KEY_ROW1 = "ERA5",        "targets"
# ROW2_LABEL, KEY_ROW2 = "Persistence", "predictions"
#
# # 区域经纬与分辨率（32×32, 0.25° 分辨率）
# LON_MIN, LON_MAX = 115.0, 122.75
# LAT_MIN, LAT_MAX = 29.25, 37.0
# NX, NY = 32, 32
#
# # 颜色设置：默认根据数据百分位拉伸，也可手动固定为常值段
# CMAP = "viridis"                       # 蓝-绿-黄
# VMIN, VMAX = None, None                # 若要固定色标，给定数值，否则保持 None
# PERCENTILES = (1, 99)                  # 自动拉伸使用的分位点
#
# # 布局/样式
# FIGSIZE = (14, 7)                      # 图整体尺寸；之后会紧凑排版
# FONT   = "Times New Roman"
# DRAW_GRIDLINES = True                  # 是否绘制经纬网格线
# # 使用 Cartopy Gridliner 的文本标签（默认 False，避免与坐标轴刻度重复）
# USE_GRIDLINER_LABELS = False
# ADD_COASTLINE  = True
# ADD_BORDERS    = True
# # 输出文件前缀；将分别生成 "<前缀>_raw.png" 与 "<前缀>_smooth.png"
# OUTPUT_BASENAME = "wind_compare_map"
# # ==========================================================================
#
# import numpy as np
# import matplotlib.pyplot as plt
# import cartopy.crs as ccrs
# import cartopy.feature as cfeature
# from matplotlib.ticker import FixedLocator, FuncFormatter
# from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
#
# plt.rcParams["font.family"] = FONT
#
# def gaussian_kernel1d(sigma, radius=None):
#     if sigma <= 0:
#         return np.array([1.0], dtype=np.float32)
#     if radius is None:
#         radius = max(1, int(3.0 * sigma + 0.5))
#     x = np.arange(-radius, radius + 1, dtype=np.float32)
#     k = np.exp(-(x**2) / (2 * sigma * sigma))
#     k /= k.sum()
#     return k
#
# def gaussian_blur2d(arr, sigma=1.0):
#     """对 3D 数组 (T, H, W) 在空间维做高斯平滑；无 SciPy 依赖。"""
#     if sigma is None or sigma <= 0:
#         return arr.copy()
#     k = gaussian_kernel1d(sigma)
#     # 采用镜像填充后进行一维可分离卷积
#     def conv1d(a, k, axis):
#         pad = len(k) // 2
#         a_pad = np.pad(a, [(0,0)]*axis + [(pad,pad)] + [(0,0)]*(a.ndim-axis-1), mode='reflect')
#         out = np.zeros_like(a, dtype=np.float32)
#         for i, w in enumerate(k):
#             sl = [slice(None)]*a_pad.ndim
#             sl[axis] = slice(i, i + a.shape[axis])
#             out += w * a_pad[tuple(sl)]
#         return out
#     out = conv1d(arr, k, axis=1)  # H 方向
#     out = conv1d(out, k, axis=2)  # W 方向
#     return out
#
# def uv_to_speed(arr, sample_index=0):
#     """支持多种维度输入，将 (u,v) -> 标量 speed，输出形状 (T, H, W)。"""
#     a = np.asarray(arr)
#     if a.ndim == 5:
#         # (B, T, C, H, W) 或 (B, T, H, W, C)
#         if a.shape[2] == 2:
#             u = a[sample_index, :, 0, ...]
#             v = a[sample_index, :, 1, ...]
#         elif a.shape[-1] == 2:
#             u = a[sample_index, :, ..., 0]
#             v = a[sample_index, :, ..., 1]
#         else:
#             raise ValueError("5D 输入未找到 (C=2) 通道顺序")
#     elif a.ndim == 4:
#         # (T, C, H, W) 或 (T, H, W, C)
#         if a.shape[1] == 2:
#             u = a[:, 0, ...]
#             v = a[:, 1, ...]
#         elif a.shape[-1] == 2:
#             u = a[..., 0]
#             v = a[..., 1]
#         else:
#             raise ValueError("4D 输入未找到 (C=2) 通道顺序")
#     elif a.ndim == 3:
#         # (C, H, W) 或 (H, W, C) 且仅 1 个时间步
#         if a.shape[0] == 2:
#             u = a[0, ...][None, ...]
#             v = a[1, ...][None, ...]
#         elif a.shape[-1] == 2:
#             u = a[..., 0][None, ...]
#             v = a[..., 1][None, ...]
#         else:
#             raise ValueError("3D 输入未找到 (C=2) 通道顺序")
#     else:
#         raise ValueError(f"不支持的维度：{a.shape}")
#     return np.sqrt(u**2 + v**2).astype(np.float32)  # (T, H, W)
#
# def ordinal(n):
#     return f"{n}{'st' if n%10==1 and n%100!=11 else 'nd' if n%10==2 and n%100!=12 else 'rd' if n%10==3 and n%100!=13 else 'th'}"
#
# # ---- 生成经纬网格（绘图顶点）----
# lon = np.linspace(LON_MIN, LON_MAX, NX)
# lat = np.linspace(LAT_MIN, LAT_MAX, NY)
# lon2d, lat2d = np.meshgrid(lon, lat)
#
# # ---- 读取数据并转风速 ----
# d = np.load(NPZ_PATH)
# ws_row1 = uv_to_speed(d[KEY_ROW1], SAMPLE_INDEX)  # (T, H, W)
# ws_row2 = uv_to_speed(d[KEY_ROW2], SAMPLE_INDEX)
#
# # 合法性
# for t in TIME_IDX:
#     assert 0 <= t < ws_row1.shape[0] and 0 <= t < ws_row2.shape[0], "时间索引越界"
#
# # ---- 统一色标 ----
# if VMIN is None or VMAX is None:
#     # 取所选时次，合并后按分位点
#     stack = np.concatenate([ws_row1[TIME_IDX], ws_row2[TIME_IDX]], axis=0)
#     vmin = np.nanpercentile(stack, PERCENTILES[0])
#     vmax = np.nanpercentile(stack, PERCENTILES[1])
# else:
#     vmin, vmax = VMIN, VMAX
#
# def draw_and_save(ws_row1, ws_row2, out_path):
#     proj = ccrs.PlateCarree()
#     fig = plt.figure(figsize=FIGSIZE)
#     axes = []
#
#     for r, (label, ws) in enumerate([(ROW1_LABEL, ws_row1), (ROW2_LABEL, ws_row2)]):
#         for c, t in enumerate(TIME_IDX):
#             ax = plt.subplot(2, 3, r*3 + c + 1, projection=proj)
#             ax.set_extent([LON_MIN, LON_MAX, LAT_MIN, LAT_MAX], crs=proj)
#             im = ax.pcolormesh(lon2d, lat2d, ws[t], transform=proj, cmap=CMAP, vmin=vmin, vmax=vmax, shading="auto")
#             if ADD_COASTLINE: ax.add_feature(cfeature.COASTLINE, linewidth=0.6)
#             if ADD_BORDERS:   ax.add_feature(cfeature.BORDERS,   linewidth=0.5)
#             if DRAW_GRIDLINES:
#                 gl = ax.gridlines(draw_labels=USE_GRIDLINER_LABELS, linewidth=0.3, alpha=0.6)
#                 # 统一关闭不需要的边标签（避免与轴刻度重复）
#                 try:
#                     gl.top_labels = False
#                     gl.right_labels = False
#                     gl.left_labels  = (c == 0) if USE_GRIDLINER_LABELS else False
#                     gl.bottom_labels= (r == 1) if USE_GRIDLINER_LABELS else False
#                 except Exception:
#                     if hasattr(gl, 'xlabels_top'):    gl.xlabels_top = False
#                     if hasattr(gl, 'ylabels_right'):  gl.ylabels_right = False
#                     if hasattr(gl, 'ylabels_left'):   gl.ylabels_left = (c == 0) if USE_GRIDLINER_LABELS else False
#                     if hasattr(gl, 'xlabels_bottom'): gl.xlabels_bottom = (r == 1) if USE_GRIDLINER_LABELS else False
#
#                 if not USE_GRIDLINER_LABELS:
#                     ax.set_xticks(np.linspace(LON_MIN, LON_MAX, 5))
#                     ax.set_yticks(np.linspace(LAT_MIN, LAT_MAX, 5))
#                     ax.xaxis.set_major_formatter(LongitudeFormatter(number_format='.0f'))
#                     ax.yaxis.set_major_formatter(LatitudeFormatter(number_format='.0f'))
#
#             # ——— 修改处：始终显示坐标轴刻度文字（避免“没有坐标轴”的现象）
#             if USE_GRIDLINER_LABELS:
#                 # 若用 Gridliner 出文字，则隐藏轴刻度文字，防重复
#                 ax.tick_params(labelleft=False, labelbottom=False)
#             else:
#                 # 显示所有子图的 x/y 轴刻度文字
#                 ax.tick_params(labelleft=True, labelbottom=True)
#
#             # 列标题（只在第一行写）
#             if r == 0:
#                 ax.set_title(
#                     f"T = {ordinal(c+1 if TIME_IDX==[0,1,2] else [1,3,6][c])} hour" if TIME_IDX==[0,2,5] else f"T = {t+1}th hour",
#                     fontsize=13, pad=8
#                 )
#
#             # 行标签（每行第一幅图写一次），位置更靠左，避免与 33°N 接近
#             if c == 0:
#                 # 更靠左，避免与 33°N 等刻度靠得太近
#                 ax.text(-0.28, 0.5, label, transform=ax.transAxes, ha="right", va="center", fontsize=14, rotation=90)
#
#             # 颜色条
#             cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
#             cb.set_label("Wind speed (m/s)", fontsize=10)
#             axes.append(ax)
#
#     fig.tight_layout()
#     plt.savefig(out_path, bbox_inches="tight", dpi=300)
#     plt.close(fig)
#
# # —— 生成两张图：原图 与 平滑后 ——
# raw_path = f"{OUTPUT_BASENAME}_raw.png"
# smooth_path = f"{OUTPUT_BASENAME}_smooth.png"
#
# draw_and_save(ws_row1, ws_row2, raw_path)
#
# # 对风速做轻度高斯平滑后再画图
# ws_row1_s = gaussian_blur2d(ws_row1, sigma=1.0)
# ws_row2_s = gaussian_blur2d(ws_row2, sigma=1.0)
# draw_and_save(ws_row1_s, ws_row2_s, smooth_path)
#
# print(f"Saved: {raw_path}")
# print(f"Saved: {smooth_path}")
#
#
import io

import numpy as np
import matplotlib.pyplot as plt
import os
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.ticker import FixedLocator
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
import base64


# ===============================================================
# 统一接口：外部只需调用 draw_and_save(output_dir, npz_path)
# ===============================================================
def draw_and_save(
    npz_path: str,
    time_idx: list = [0, 2, 5],
    output_dir: str=r"D:\Code\Python\oceanSTforecast\backend\resources\image",
    sample_index: int = 0,
    row1_label: str = "ERA5",
    row2_label: str = "Persistence",
    key_row1: str = "targets",
    key_row2: str = "predictions",
    lon_min: float = 115.0,
    lon_max: float = 122.75,
    lat_min: float = 29.25,
    lat_max: float = 37.0,
    nx: int = 32,
    ny: int = 32,
    cmap: str = "viridis",
    vmin: float = None,
    vmax: float = None,
    percentiles: tuple = (1, 99),
    figsize: tuple = (14, 7),
    font: str = "Times New Roman",
    draw_gridlines: bool = True,
    use_gridliner_labels: bool = False,
    add_coastline: bool = True,
    add_borders: bool = True,
    output_basename: str = "wind_compare_map"
):
    """
    绘制 ERA5 与 Persistence 风速对比图并保存。
    可直接被 Flask/Celery 调用。
    """

    # ============ 样式配置 ============
    plt.rcParams["font.family"] = font
    os.makedirs(output_dir, exist_ok=True)

    # ============ 工具函数 ============
    def gaussian_kernel1d(sigma, radius=None):
        if sigma <= 0:
            return np.array([1.0], dtype=np.float32)
        if radius is None:
            radius = max(1, int(3.0 * sigma + 0.5))
        x = np.arange(-radius, radius + 1, dtype=np.float32)
        k = np.exp(-(x**2) / (2 * sigma * sigma))
        k /= k.sum()
        return k

    def gaussian_blur2d(arr, sigma=1.0):
        """对 3D 数组 (T, H, W) 在空间维做高斯平滑。"""
        if sigma is None or sigma <= 0:
            return arr.copy()
        k = gaussian_kernel1d(sigma)
        def conv1d(a, k, axis):
            pad = len(k) // 2
            a_pad = np.pad(a, [(0,0)]*axis + [(pad,pad)] + [(0,0)]*(a.ndim-axis-1), mode='reflect')
            out = np.zeros_like(a, dtype=np.float32)
            for i, w in enumerate(k):
                sl = [slice(None)]*a_pad.ndim
                sl[axis] = slice(i, i + a.shape[axis])
                out += w * a_pad[tuple(sl)]
            return out
        out = conv1d(arr, k, axis=1)
        out = conv1d(out, k, axis=2)
        return out

    def uv_to_speed(arr, sample_index=0):
        """将 (u,v) 转为风速 (T,H,W)。"""
        a = np.asarray(arr)
        if a.ndim == 5:
            if a.shape[2] == 2:
                u = a[sample_index, :, 0, ...]
                v = a[sample_index, :, 1, ...]
            elif a.shape[-1] == 2:
                u = a[sample_index, :, ..., 0]
                v = a[sample_index, :, ..., 1]
            else:
                raise ValueError("5D 输入未找到 (C=2) 通道")
        elif a.ndim == 4:
            if a.shape[1] == 2:
                u = a[:, 0, ...]
                v = a[:, 1, ...]
            elif a.shape[-1] == 2:
                u = a[..., 0]
                v = a[..., 1]
            else:
                raise ValueError("4D 输入未找到 (C=2) 通道")
        elif a.ndim == 3:
            if a.shape[0] == 2:
                u = a[0, ...][None, ...]
                v = a[1, ...][None, ...]
            elif a.shape[-1] == 2:
                u = a[..., 0][None, ...]
                v = a[..., 1][None, ...]
            else:
                raise ValueError("3D 输入未找到 (C=2) 通道")
        else:
            raise ValueError(f"不支持的维度：{a.shape}")
        return np.sqrt(u**2 + v**2).astype(np.float32)

    def ordinal(n):
        return f"{n}{'st' if n%10==1 and n%100!=11 else 'nd' if n%10==2 and n%100!=12 else 'rd' if n%10==3 and n%100!=13 else 'th'}"

    # ============ 数据读取 ============
    d = np.load(npz_path)
    ws_row1 = uv_to_speed(d[key_row1], sample_index)
    ws_row2 = uv_to_speed(d[key_row2], sample_index)

    for t in time_idx:
        assert 0 <= t < ws_row1.shape[0] and 0 <= t < ws_row2.shape[0], "时间索引越界"

    # 经纬度网格
    lon = np.linspace(lon_min, lon_max, nx)
    lat = np.linspace(lat_min, lat_max, ny)
    lon2d, lat2d = np.meshgrid(lon, lat)

    # 色标范围
    if vmin is None or vmax is None:
        stack = np.concatenate([ws_row1[time_idx], ws_row2[time_idx]], axis=0)
        vmin = np.nanpercentile(stack, percentiles[0])
        vmax = np.nanpercentile(stack, percentiles[1])

    # ============ 绘图函数 ============
    # 内部绘图函数，返回 base64
    def plot_to_base64(ws_data, title=""):
        fig = plt.figure(figsize=(5, 4))
        ax = plt.subplot(1, 1, 1, projection=ccrs.PlateCarree())
        ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
        im = ax.pcolormesh(lon2d, lat2d, ws_data, transform=ccrs.PlateCarree(),
                           cmap=cmap, vmin=vmin, vmax=vmax, shading="auto")
        if add_coastline: ax.add_feature(cfeature.COASTLINE, linewidth=0.6)
        if add_borders: ax.add_feature(cfeature.BORDERS, linewidth=0.5)
        ax.set_title(title)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label("Wind speed (m/s)", fontsize=8)

        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        return base64.b64encode(buf.read()).decode("utf-8")

        # 遍历时间步，生成 base64 图像列表

    targets_list = [plot_to_base64(ws_row1[t], f"{row1_label} T={t}") for t in time_idx]
    predicts_list = [plot_to_base64(ws_row2[t], f"{row2_label} T={t}") for t in time_idx]

    _plot = lambda w1, w2, p: plt.imsave(p, np.hstack([w1[0], w2[0]]))  # 简化保存，仅保留占位

    return {
        "targets_list": targets_list,
        "predicts_list": predicts_list
    }
