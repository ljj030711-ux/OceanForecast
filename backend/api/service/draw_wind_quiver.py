import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.ticker import MultipleLocator, FuncFormatter

mpl.rcParams["font.family"] = "Times New Roman"
mpl.rcParams["axes.unicode_minus"] = False


# ======================== 工具函数 ========================
def _extract_uv_field(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """从 npz 数组中提取单帧 (u, v) 风场 (lat × lon)。"""
    data = np.asarray(arr)
    data = np.squeeze(data)

    if data.ndim < 3:
        raise ValueError(f"Unsupported array shape for UV field: {data.shape}")

    comp_axes = [i for i, s in enumerate(data.shape) if s == 2]
    if not comp_axes:
        raise ValueError(f"No component axis of size 2 found in shape {data.shape}")
    comp_axis = comp_axes[0]

    data = np.moveaxis(data, comp_axis, 0)  # data[0]=u, data[1]=v
    spatial_axes = [i for i, s in enumerate(data.shape) if s == 32]
    if len(spatial_axes) >= 2:
        lat_axis, lon_axis = spatial_axes[:2]
        reduce_axes = tuple(i for i in range(data.ndim) if i not in (0, lat_axis, lon_axis))
        if reduce_axes:
            data = data.mean(axis=reduce_axes, keepdims=False)
        spatial_axes = [i for i, s in enumerate(data.shape) if s == 32]
        lat_axis, lon_axis = spatial_axes[:2]
        if (lat_axis, lon_axis) != (1, 2):
            data = np.moveaxis(data, (lat_axis, lon_axis), (1, 2))
        u, v = np.array(data[0]), np.array(data[1])
    else:
        axes_to_keep = (0, data.ndim - 2, data.ndim - 1)
        reduce_axes = tuple(i for i in range(data.ndim) if i not in axes_to_keep)
        if reduce_axes:
            data = data.mean(axis=reduce_axes, keepdims=False)
        u, v = np.array(data[0]), np.array(data[1])

    if u.ndim != 2 or v.ndim != 2:
        u = u.reshape(u.shape[-2], u.shape[-1])
        v = v.reshape(v.shape[-2], v.shape[-1])
    return u, v


# ======================== 主绘图逻辑 ========================
def draw_and_save(npz_path: str, save_path=r"D:\Code\Python\oceanSTforecast\backend\resources\image\wind_quiver.png"):
    """
    绘制风向风速矢量图（ERA5 vs Persistence）

    参数:
        npz_path: str — 含 'targets' 和 'predictions' 的 npz 文件路径
        save_path: str | None — 保存路径（默认与 npz 同目录）
    """
    lat_min, lat_max = 29.25, 37.0
    lon_min, lon_max = 115.0, 122.75
    n = 32
    lats = np.linspace(lat_min, lat_max, n)
    lons = np.linspace(lon_min, lon_max, n)

    lat_sel = lats[-16:]
    lon_sel = lons[:16]
    Lon, Lat = np.meshgrid(lon_sel, lat_sel)

    data = np.load(npz_path)
    if "targets" not in data or "predictions" not in data:
        raise KeyError("NPZ 必须包含 'targets' 和 'predictions' 键。")

    u_t, v_t = _extract_uv_field(data["targets"])
    u_p, v_p = _extract_uv_field(data["predictions"])

    U_t, V_t = u_t[-16:, :16], v_t[-16:, :16]
    U_p, V_p = u_p[-16:, :16], v_p[-16:, :16]

    speed_t = np.sqrt(U_t ** 2 + V_t ** 2)
    speed_p = np.sqrt(U_p ** 2 + V_p ** 2)
    vmax = float(np.nanmax([speed_t.max(), speed_p.max()]))
    scale = vmax * 3.2 if vmax > 0 else 1.0

    typical_speed = float(np.nanmedian(np.concatenate([speed_t.ravel(), speed_p.ravel()])))
    typical_speed = max(typical_speed, 1e-6)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2), constrained_layout=False)
    titles = ["ERA5", "Persistence"]
    fields = [(U_t, V_t), (U_p, V_p)]

    for ax, title, (U, V) in zip(axes, titles, fields):
        q = ax.quiver(
            Lon,
            Lat,
            U,
            V,
            color="black",
            pivot="middle",
            angles="xy",
            scale_units="xy",
            scale=scale,
            width=0.0025,
            headwidth=3.5,
            headlength=4.5,
            headaxislength=4.0,
        )
        ax.set_title(title)
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")

        dlon = lons[1] - lons[0]
        dlat = lats[1] - lats[0]
        ax.set_xlim(lon_sel.min() - dlon, lon_sel.max() + dlon)
        ax.set_ylim(lat_sel.min() - dlat, lat_sel.max() + dlat)
        ax.set_aspect("equal", adjustable="box")

        ax.xaxis.set_major_locator(MultipleLocator(0.5))
        ax.xaxis.set_minor_locator(MultipleLocator(0.25))
        ax.yaxis.set_major_locator(MultipleLocator(0.5))
        ax.yaxis.set_minor_locator(MultipleLocator(0.25))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:.1f}°E"))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, pos: f"{y:.1f}°N"))

        ax.quiverkey(q, X=1.05, Y=0.5, U=12, label="", angle=90, coordinates="axes")
        ax.text(
            1.10, 0.5, "Vector wind speed",
            rotation=90, va="center", ha="center",
            transform=ax.transAxes, fontsize=9,
        )

    fig.subplots_adjust(wspace=0.40, left=0.08, right=0.92, top=0.90, bottom=0.10)

    if save_path is None:
        save_path = os.path.join(os.path.dirname(npz_path) or ".", "wind_quiver.png")

    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"[OK] Saved wind quiver figure to: {save_path}")
