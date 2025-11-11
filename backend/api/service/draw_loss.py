import os
import re
import numpy as np
import matplotlib.pyplot as plt

# ===================== 数据解析部分 =====================
def parse_results_file(path: str):
    """
    解析模型结果文件，返回格式：
    {
        "ModelA": {"RMSE": [...], "MAE": [...], "ACC": [...]},
        "ModelB": {...}
    }
    """
    models = {}
    current = None
    pattern = {
        "RMSE": re.compile(r"RMSE:\s*\[([^\]]+)\]", re.IGNORECASE),
        "MAE": re.compile(r"MAE:\s*\[([^\]]+)\]", re.IGNORECASE),
        "ACC": re.compile(r"ACC:\s*\[([^\]]+)\]", re.IGNORECASE),
    }

    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("="):
                continue
            if ":" not in line:
                current = line
                if current not in models:
                    models[current] = {"RMSE": [], "MAE": [], "ACC": []}
                continue
            if current is None:
                continue
            for key, rgx in pattern.items():
                m = rgx.search(line)
                if m:
                    try:
                        val = float(m.group(1).strip())
                    except ValueError:
                        try:
                            val = float(m.group(1).split(",")[0].strip())
                        except Exception:
                            continue
                    models[current][key].append(val)
    return models


def pretty_name(raw: str) -> str:
    """规范模型名显示"""
    s = raw.strip()
    low = s.lower()
    if low.startswith("persistence"):
        return "Persistence"
    if "convlstm" in low:
        return "ConvLSTM"
    if "e3dlstm" in s:
        return "E3DLSTM"
    if "simvp" in low:
        return "SimVP"
    if "phydnet" in low:
        return "PhyDNet"
    if "wpn" in low:
        return "WPN"
    if "mad" in s:
        return "MAD"
    if "_" in s:
        s = s.split("_")[0]
    if " " in s:
        s = s.split()[0]
    return s


# ===================== 绘图核心部分 =====================
def _plot_metric(models, metric: str, ylabel: str):
    """
    实际绘图逻辑函数。
    返回 matplotlib.figure.Figure 对象。
    """
    styles = [
        "ko-", "b^-", "gv-", "c>-", "ys-", "m<-", "r*-", "mp-"
    ]

    fig = plt.figure(figsize=(8, 6))
    y_all = []
    x_max = 0

    for i, (model_raw, metrics) in enumerate(sorted(models.items(), key=lambda x: pretty_name(x[0]))):
        seq = metrics.get(metric, [])
        if not seq:
            continue
        hours = np.arange(1, len(seq) + 1)
        style = styles[i % len(styles)]
        label = pretty_name(model_raw)
        plt.plot(hours, seq, style, linewidth=1, markersize=3, label=label)
        y_all.extend(seq)
        x_max = max(x_max, len(seq))

    plt.xlabel("Time [Hour]", fontsize=14)
    plt.ylabel(ylabel, fontsize=14)

    if x_max > 0:
        plt.xlim(1, x_max)
        plt.xticks(np.arange(1, x_max + 1, 2))
    if y_all:
        y_min, y_max = min(y_all), max(y_all)
        pad = max(0.05 * (y_max - y_min), 0.05)
        lo = 0 if y_min >= 0 else y_min - pad
        hi = y_max + pad
        plt.ylim(lo, hi)

    plt.grid(True, linestyle="--", alpha=0.6)
    ax = plt.gca()
    handles, labels = ax.get_legend_handles_labels()
    seen = {}
    uniq_handles = []
    uniq_labels = []
    for h, lb in zip(handles, labels):
        if lb not in seen:
            seen[lb] = True
            uniq_handles.append(h)
            uniq_labels.append(lb)
    ax.legend(uniq_handles, uniq_labels, loc="upper left", fontsize=12)
    plt.tight_layout()

    return fig


# ===================== 统一外部接口 =====================
def draw_and_save(results_path: str, output_dir: str):
    """
    通用绘制接口：解析结果文件并绘制 RMSE/MAE/ACC 图像

    Parameters
    ----------
    results_path : str
        结果文件路径，如 "最终选取的.txt"
    output_dir : str
        输出图像目录
    """
    os.makedirs(output_dir, exist_ok=True)

    models = parse_results_file(results_path)
    if not models:
        raise RuntimeError(f"未能从文件中解析到模型数据: {results_path}")

    plt.rcParams["font.size"] = 12
    plt.rcParams["font.family"] = "Times New Roman"

    # 三个指标
    metrics = [
        ("RMSE", "Wind Speed RMSE [m/s]"),
        ("MAE", "Wind Speed MAE [m/s]"),
        ("ACC", "ACC"),
    ]

    for metric, ylabel in metrics:
        fig = _plot_metric(models, metric, ylabel)
        save_path = os.path.join(output_dir, f"{metric}.png")
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"[INFO] {metric} 图保存至: {save_path}")


# ===================== 独立运行入口 =====================
if __name__ == "__main__":
    draw_and_save(results_path="最终选取的.txt", output_dir="./output_loss")
