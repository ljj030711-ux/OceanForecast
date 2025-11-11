import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


# ==========================================================
# 工具函数
# ==========================================================
def uv_to_speed_dir(u, v, dir_type="from"):
    u = np.asarray(u)
    v = np.asarray(v)
    w = np.hypot(u, v)
    ang = np.degrees(np.arctan2(v, u))  # 东为0°,逆时针+
    if dir_type == "from":
        wd = (270.0 - ang) % 360.0
    else:
        wd = (90.0 - ang) % 360.0
    return w, wd


def ij_from_latlon(lat, lon, lat_min, lon_min, ddeg):
    return int(np.floor((lat - lat_min) / ddeg)), int(np.floor((lon - lon_min) / ddeg))


def fetch_point_uv(arr, iy, ix, flip_lat=False):
    arr = np.asarray(arr)
    if arr.ndim == 5:
        H = arr.shape[-2]
        iy = H - 1 - iy if flip_lat else iy
        u = arr[..., 0, iy, ix].reshape(-1)
        v = arr[..., 1, iy, ix].reshape(-1)
    elif arr.ndim == 4:
        H = arr.shape[-2]
        iy = H - 1 - iy if flip_lat else iy
        u = arr[:, 0, iy, ix].reshape(-1)
        v = arr[:, 1, iy, ix].reshape(-1)
    elif arr.ndim == 3:
        H = arr.shape[-2]
        iy = H - 1 - iy if flip_lat else iy
        u = np.array([arr[0, iy, ix]])
        v = np.array([arr[1, iy, ix]])
    else:
        raise ValueError(f"Unsupported shape: {arr.shape}")
    m = np.isfinite(u) & np.isfinite(v)
    return u[m], v[m]


def histogram_dir_speed(wd_deg, spd, K=16, spd_edges=None):
    if spd_edges is None:
        spd_edges = np.array([0, 3, 6, 9, 12, 15, 18, 21, np.inf], float)  # 8档
    wd = np.asarray(wd_deg) % 360.0
    spd = np.asarray(spd)
    dir_idx = np.floor(((wd + 11.25) % 360.0) / (360.0 / K)).astype(int)
    J = len(spd_edges) - 1
    spd_idx = np.digitize(spd, spd_edges, right=False) - 1
    spd_idx = np.clip(spd_idx, 0, J - 1)
    H2 = np.zeros((K, J), float)
    np.add.at(H2, (dir_idx, spd_idx), 1.0)
    total = H2.sum()
    pct = (H2 / total * 100.0) if total > 0 else H2
    return pct, pct.sum(axis=1)


def nice_rmax(pct_max):
    return 10.0 if pct_max <= 0 else max(np.ceil(pct_max / 2) * 2, 10.0)


# 常量设置
SPEED_COLORS = ["#2ca02c", "#1f77b4", "#17becf", "#bcbd22", "#ff7f0e",
                "#d62728", "#9467bd", "#aec7e8"]
SPEED_LABELS = ["0–3 m/s", "3–6 m/s", "6–9 m/s", "9–12 m/s",
                "12–15 m/s", "15–18 m/s", "18–21 m/s", "≥21 m/s"]
COMPASS16 = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
             "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]


def plot_wind_rose(ax, pct_dir_speed, title="", rmax=None, show_legend=False):
    K, J = pct_dir_speed.shape
    centers_deg = np.arange(0.0, 360.0, 360.0 / K)
    theta = np.deg2rad(centers_deg)
    width = np.deg2rad(360.0 / K)
    dir_pct = pct_dir_speed.sum(axis=1)
    if rmax is None:
        rmax = nice_rmax(dir_pct.max())

    bottoms = np.zeros(K)
    for j in range(J):
        heights = pct_dir_speed[:, j]
        ax.bar(theta, heights, width=width, bottom=bottoms,
               align='center', edgecolor='white', linewidth=0.6,
               color=SPEED_COLORS[j], label=SPEED_LABELS[j])
        bottoms += heights

    ax.set_theta_zero_location('N')
    ax.set_theta_direction(-1)
    ax.set_thetagrids(np.arange(0, 360, 360.0 / K), labels=COMPASS16)
    ax.set_rmax(rmax)
    ax.set_rticks(np.arange(0, rmax + 1e-9, 2.0))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    ax.set_rlabel_position(225)
    ax.set_title(title, y=1.08, fontsize=14, fontweight='bold')

    if show_legend:
        leg = ax.legend(loc='center left', bbox_to_anchor=(1.05, 0.5),
                        frameon=True, fontsize=10, title=None)
        leg._legend_box.align = "left"


def draw_wind_rose(npz_path, iy=16, ix=16, lat=None, lon=None,
                    lat_min=29.25, lon_min=115.00, ddeg=0.25,
                    flip_lat=False, dir_type="from"):
    """
    内部绘图逻辑函数，返回 matplotlib.figure.Figure 对象。
    """
    data = np.load(npz_path)
    if "predictions" not in data or "targets" not in data:
        raise KeyError("NPZ 文件必须包含 'predictions' 与 'targets'。")

    # 经纬度转索引
    if lat is not None and lon is not None:
        iy, ix = ij_from_latlon(lat, lon, lat_min, lon_min, ddeg)

    u_tg, v_tg = fetch_point_uv(data["targets"], iy, ix, flip_lat=flip_lat)
    u_pr, v_pr = fetch_point_uv(data["predictions"], iy, ix, flip_lat=flip_lat)

    w_tg, wd_tg = uv_to_speed_dir(u_tg, v_tg, dir_type=dir_type)
    w_pr, wd_pr = uv_to_speed_dir(u_pr, v_pr, dir_type=dir_type)

    pct_tg, _ = histogram_dir_speed(wd_tg, w_tg, K=16)
    pct_pr, _ = histogram_dir_speed(wd_pr, w_pr, K=16)

    print(f"[INFO] 样本数: targets={w_tg.size}, preds={w_pr.size}; mean speed: "
          f"{np.nanmean(w_tg):.2f}/{np.nanmean(w_pr):.2f} m/s")

    # 生成图
    fig, axes = plt.subplots(1, 2, subplot_kw={"projection": "polar"},
                             figsize=(11, 5), dpi=300, constrained_layout=True)
    rmax = nice_rmax(max(pct_tg.sum(1).max(), pct_pr.sum(1).max()))
    plot_wind_rose(axes[0], pct_tg, title="ERA5", rmax=rmax, show_legend=True)
    plot_wind_rose(axes[1], pct_pr, title="Persistence", rmax=rmax, show_legend=False)
    return fig


def draw_and_save(npz_path, output_path=r"D:\Code\Python\oceanSTforecast\backend\resources\image\rose_point.png",
                  iy=16, ix=16, lat=None, lon=None,
                  flip_lat=False, dir_type="from"):
    """
    通用绘图接口：绘制风玫瑰图并保存。
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig = draw_wind_rose(npz_path, iy=iy, ix=ix, lat=lat, lon=lon,
                          flip_lat=flip_lat, dir_type=dir_type)
    fig.savefig(output_path, bbox_inches='tight')
    plt.close(fig)
    print(f"[OK] Saved wind rose to {output_path}")
