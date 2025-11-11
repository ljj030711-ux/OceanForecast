import os
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import torch

from backend.api.util import evaluation_metrics


def load_data(npy_path):
    """
    读取 NPY 文件并转为 torch.Tensor 格式
    假设数据形状为 (time, channel, lat, lon)
    """
    data = np.load(npy_path)
    data = torch.tensor(data, dtype=torch.float32)
    print(f"✅ 数据加载成功: {npy_path}")
    print(f"   数据形状: {tuple(data.shape)} (time, var, lat, lon)")
    return data

def model_persistence(x):
    """
    持久性模型（Persistence Model）
    简单地将当前时刻的输入作为下一个时刻的预测结果。
    """
    return x

def run_persistence_model(npy_path, save_dir=r"D:\Code\Python\oceanSTforecast\backend\resources\data\npz"):
    # 加载数据
    data = load_data(npy_path)

    # 定义输入（t-1）与目标（t）
    x = data[:-1]   # 前 N-1 个时刻作为输入
    y_true = data[1:]  # 后 N-1 个时刻作为真值

    # 模型预测
    y_pred = model_persistence(x)

    # 计算评估指标
    rmse = evaluation_metrics.weighted_rmse_torch(y_pred, y_true)
    mae = evaluation_metrics.weighted_mae_torch(y_pred, y_true)
    acc = evaluation_metrics.weighted_acc_torch(y_pred, y_true)

    print("\n📊 模型评估结果（Persistence Model）")
    for i in range(len(rmse)):
        print(f"变量{i}: RMSE={rmse[i]:.4f}, MAE={mae[i]:.4f}, ACC={acc[i]:.4f}")

    # ===============================
    # 💾 保存预测结果与指标到 .npz 文件
    # .npz文件本质上就是多个.npy文件的打包形式
    # 可以把它理解成一个“字典格式的压缩包”，每个键（key）对应一个 .npy 数据数组（value）。
    # result.npz
    # ├── y_pred.npy(预测结果)
    # ├── y_true.npy(真实结果)
    # └── rmse.npy(评估指标)
    # ...所有存进去的属性都有对应的npy
    # ===============================
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = save_dir / f"persistence_result_{timestamp}.npz"

    # 假设纬度范围为 29.25~37，共 32 点
    lat = np.linspace(29.25, 37, num=y_true.shape[-2], endpoint=True)
    lon = np.linspace(115.0, 122.75, num=y_true.shape[-1], endpoint=True)

    np.savez_compressed(
        save_path,
        predictions=y_pred.cpu().numpy(),
        targets=y_true.cpu().numpy(),
        rmse=rmse,
        mae=mae,
        acc=acc,
        lat=lat,
        lon=lon
    )

    print(f"\n✅ 结果已保存至: {save_path}")
    # ===============================
    # 📄 同时保存评估指标到 TXT 文件
    # ===============================
    txt_path = save_dir / f"persistence_metrics_{timestamp}.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("Persistence Model Evaluation Results\n")
        f.write(f"Generated at: {datetime.now()}\n\n")
        f.write(f"{'Variable':<10}{'RMSE':<15}{'MAE':<15}{'ACC':<15}\n")
        f.write("-" * 55 + "\n")

        for i in range(len(rmse)):
            f.write(f"{i:<10}{rmse[i]:<15.6f}{mae[i]:<15.6f}{acc[i]:<15.6f}\n")

    print(f"✅ 指标TXT文件已保存: {txt_path}")

    return {
        "npz_path": str(save_path),
        "txt_path": str(txt_path),
        "timestamp": timestamp,
        "metrics": {
            "rmse": rmse.tolist(),
            "mae": mae.tolist(),
            "acc": acc.tolist()
        }
    }

def evaluate_persistence_model_torch_by_range(
    npy_path,
    start_time,
    end_time,
    start_origin="2005-01-01 00",
    device="cuda" if torch.cuda.is_available() else "cpu",
    output_txt="persistence_eval_result.txt"
):
    """
    使用 PyTorch 计算 persistence 模型在指定时间段内的评估结果（逐日）。
    每次使用当天预测下一天的数据。
    返回逐日评估指标（values列表）及平均值。
    """
    print("📂 加载数据中...")
    data = np.load(npy_path)  # shape (T, C, H, W)
    print("✅ 数据加载成功，形状:", data.shape)

    # -------------------------
    # 时间索引计算
    # -------------------------
    fmt = "%Y-%m-%d %H"
    t0 = datetime.strptime(start_origin, fmt)
    t_start = datetime.strptime(start_time, fmt)
    t_end = datetime.strptime(end_time, fmt)
    start_idx = int((t_start - t0).total_seconds() / 3600)
    end_idx = int((t_end - t0).total_seconds() / 3600)

    if start_idx < 0 or end_idx >= data.shape[0]:
        raise ValueError("时间超出数据范围！")
    if end_idx - start_idx < 48:
        raise ValueError("时间段太短（至少需要2天）！")

    print(f"⏱ 时间范围索引: {start_idx} ~ {end_idx}")

    # ---------- （准备逐日评估容器） ----------
    # 我们需要为 24 小时准备累加器（hour 0..23）
    num_hours = 24
    RMSE_acc = [0.0] * num_hours
    MAE_acc = [0.0] * num_hours
    ACC_acc = [0.0] * num_hours
    MSE_acc = [0.0] * num_hours
    Comp_acc = [0.0] * num_hours
    counts = [0] * num_hours  # 记录每小时被累加了多少次（通常为天数）

    # === 新增：用于保存 npz 的累计容器 ===
    preds_all, trues_all = [], []

    # ---------- 逐日循环评估（当天 -> 下一天） ----------
    current_day_start = t_start
    while current_day_start + timedelta(hours=24) <= t_end:
        day_start_idx = start_idx + int((current_day_start - t_start).total_seconds() / 3600)
        day_end_idx = day_start_idx + 24

        # 当天和下一天的 24 小时数据块（numpy）
        y_pred_np = data[day_start_idx: day_end_idx]  # shape (24, C, H, W)
        y_true_np = data[day_start_idx + 1: day_end_idx + 1]  # shape (24, C, H, W)

        # 若最后不足 24 小时则跳出（保险）
        if y_pred_np.shape[0] < 24 or y_true_np.shape[0] < 24:
            break

        # === 累计以便最终求平均图像 ===
        preds_all.append(y_pred_np)
        trues_all.append(y_true_np)

        # 对 24 小时中的每个小时分别计算指标并累加到对应 hour 索引
        for h in range(24):
            # 单小时 numpy -> tensor (1, C, H, W)
            y_pred_h = torch.from_numpy(y_pred_np[h:h + 1]).to(device=device, dtype=torch.float32)  # (1,C,H,W)
            y_true_h = torch.from_numpy(y_true_np[h:h + 1]).to(device=device, dtype=torch.float32)  # (1,C,H,W)

            # 使用现有加权指标函数（它们接受 (T,C,H,W)），返回 per-channel；我们对 channel 做 mean 合并成单个 scalar
            rmse_ch = evaluation_metrics.weighted_rmse_torch(y_pred_h, y_true_h)  # tensor (C,)
            mae_ch = evaluation_metrics.weighted_mae_torch(y_pred_h, y_true_h)
            acc_ch = evaluation_metrics.weighted_acc_torch(y_pred_h, y_true_h)

            # 合并通道为单个 scalar（因为你不需要拆 u/v）
            rmse_val = float(rmse_ch.mean().item())
            mae_val = float(mae_ch.mean().item())
            acc_val = float(acc_ch.mean().item())

            # MSE 直接按空间+channel取均值（既然 T=1，直接算）
            mse_val = float(((y_pred_h - y_true_h) ** 2).mean().item())

            # composite_loss 支持 (T,C,H,W)，这里 T=1 也可调用（注意：composite_loss 返回 scalar tensor）
            comp_val = float(evaluation_metrics.composite_loss(y_pred_h, y_true_h, use_ssim=True).item())

            # 累加到对应小时槽
            RMSE_acc[h] += rmse_val
            MAE_acc[h] += mae_val
            ACC_acc[h] += acc_val
            MSE_acc[h] += mse_val
            Comp_acc[h] += comp_val
            counts[h] += 1

        # 打印单日摘要（可选）
        # 这里打印当天 00 时 的指标作为示例（你也可以打印整天的平均）
        print(f"📊 {current_day_start.strftime('%Y-%m-%d')} processed (counts for hour0 now {counts[0]})")

        current_day_start += timedelta(hours=24)

    # ---------- 累加后求每小时平均 ----------
    # 防止某小时 counts 为 0（理论上不会），做保护处理
    RMSE_list = [(RMSE_acc[h] / counts[h]) if counts[h] > 0 else None for h in range(num_hours)]
    MAE_list = [(MAE_acc[h] / counts[h]) if counts[h] > 0 else None for h in range(num_hours)]
    ACC_list = [(ACC_acc[h] / counts[h]) if counts[h] > 0 else None for h in range(num_hours)]
    MSE_list = [(MSE_acc[h] / counts[h]) if counts[h] > 0 else None for h in range(num_hours)]
    Comp_list = [(Comp_acc[h] / counts[h]) if counts[h] > 0 else None for h in range(num_hours)]

    # 将 None 替换为 0.0（如果你更喜欢）或保留 None 以表示缺失
    # 下面示例把 None 替换成 0.0，以便 JSON 序列化和前端绘图方便
    # 保留三位小数（四舍五入），若为 None 则填 0.0
    RMSE_list = [0.0 if v is None else round(float(v), 3) for v in RMSE_list]
    MAE_list = [0.0 if v is None else round(float(v), 3) for v in MAE_list]
    ACC_list = [0.0 if v is None else round(float(v), 3) for v in ACC_list]
    MSE_list = [0.0 if v is None else round(float(v), 3) for v in MSE_list]
    Comp_list = [0.0 if v is None else round(float(v), 3) for v in Comp_list]

    # === 新增：保存 npz 文件 ===
    preds_mean = np.mean(np.concatenate(preds_all, axis=0), axis=0)  # (C,H,W)
    trues_mean = np.mean(np.concatenate(trues_all, axis=0), axis=0)  # (C,H,W)
    npz_path_out = os.path.join(r"D:\Code\Python\oceanSTforecast\backend\resources\data\npz", f"persistence_result_{start_time}_{end_time}.npz")
    # 保存全时间维度：
    preds_concat = np.concatenate(preds_all, axis=0)  # shape (T,2,H,W)
    trues_concat = np.concatenate(trues_all, axis=0)
    np.savez(npz_path_out, predictions=preds_concat, targets=trues_concat)
    print(f"💾 平均预测结果已保存为: {npz_path_out}")

    # -------------------------
    # 计算平均值
    # -------------------------
    result_data = {
        "npz_path": npz_path_out,
        "time_range": {
            "start_data": start_time,
            "end_data": end_time
        },
        "samples": len(RMSE_list),
        "metrics": {
            "RMSE": {"values": RMSE_list, "mean": round(float(np.mean(RMSE_list)), 3)},
            "MAE": {"values": MAE_list, "mean": round(float(np.mean(MAE_list)), 3)},
            "MSE": {"values": MSE_list, "mean": round(float(np.mean(MSE_list)), 3)},
            "ACC": {"values": ACC_list, "mean": round(float(np.mean(ACC_list)), 3)},
            "CompositeLoss": {"values": Comp_list, "mean": round(float(np.mean(Comp_list)), 3)}
        }
    }

    # -------------------------
    # 写入结果文件
    # -------------------------
    result_text = f"""
=== 持久性模型（Persistence Model）逐日评估结果 ===
时间范围: {start_time} ~ {end_time}
样本天数: {len(RMSE_list)}
-----------------------------------------------
RMSE(mean): {np.mean(RMSE_list):.6f}
MAE(mean) : {np.mean(MAE_list):.6f}
ACC(mean) : {np.mean(ACC_list):.6f}
MSE(mean) : {np.mean(MSE_list):.6f}
Composite Loss(mean): {np.mean(Comp_list):.6f}
-----------------------------------------------
设备: {device}
"""
    print(result_text)
    with open(output_txt, "w", encoding="utf-8") as f:
        f.write(result_text)
    print(f"✅ 结果已保存到: {os.path.abspath(output_txt)}")

    return result_data



def evaluate_persistence_model_torch_by_single(
    npy_path,
    time,
    start_origin="2005-01-01 00",
    device="cuda" if torch.cuda.is_available() else "cpu",
    output_txt="persistence_eval_result_single.txt"
):
    """
    使用 PyTorch 计算 persistence 模型在指定一天的 24 小时预测评估指标。
    """
    print("📂 加载数据中...")
    data = np.load(npy_path)  # shape (T, C, H, W)
    print("✅ 数据加载成功，形状:", data.shape)

    # -------------------------
    # 时间索引计算
    # -------------------------
    fmt = "%Y-%m-%d %H"
    t0 = datetime.strptime(start_origin, fmt)
    t_day = datetime.strptime(time, fmt)
    start_idx = int((t_day - t0).total_seconds() / 3600)

    if start_idx < 0 or start_idx + 25 > data.shape[0]:
        raise ValueError("指定时间超出数据范围！")

    # ---------- （准备 24 小时评估容器） ----------
    num_hours = 24
    RMSE_acc = [0.0] * num_hours
    MAE_acc = [0.0] * num_hours
    ACC_acc = [0.0] * num_hours
    MSE_acc = [0.0] * num_hours
    Comp_acc = [0.0] * num_hours
    counts = [0] * num_hours

    # ---------- 单日预测 ----------
    y_pred_np = data[start_idx: start_idx + 24]      # shape (24, C, H, W)
    y_true_np = data[start_idx + 1: start_idx + 25] # shape (24, C, H, W)

    for h in range(24):
        y_pred_h = torch.from_numpy(y_pred_np[h:h + 1]).to(device=device, dtype=torch.float32)
        y_true_h = torch.from_numpy(y_true_np[h:h + 1]).to(device=device, dtype=torch.float32)

        rmse_ch = evaluation_metrics.weighted_rmse_torch(y_pred_h, y_true_h)
        mae_ch  = evaluation_metrics.weighted_mae_torch(y_pred_h, y_true_h)
        acc_ch  = evaluation_metrics.weighted_acc_torch(y_pred_h, y_true_h)
        mse_val = float(((y_pred_h - y_true_h) ** 2).mean().item())
        comp_val = float(evaluation_metrics.composite_loss(y_pred_h, y_true_h, use_ssim=True).item())

        rmse_val = float(rmse_ch.mean().item())
        mae_val  = float(mae_ch.mean().item())
        acc_val  = float(acc_ch.mean().item())

        RMSE_acc[h] += rmse_val
        MAE_acc[h]  += mae_val
        ACC_acc[h]  += acc_val
        MSE_acc[h]  += mse_val
        Comp_acc[h] += comp_val
        counts[h]   += 1

    # ---------- 求每小时平均 ----------
    RMSE_list = [RMSE_acc[h]/counts[h] for h in range(num_hours)]
    MAE_list  = [MAE_acc[h]/counts[h] for h in range(num_hours)]
    ACC_list  = [ACC_acc[h]/counts[h] for h in range(num_hours)]
    MSE_list  = [MSE_acc[h]/counts[h] for h in range(num_hours)]
    Comp_list = [Comp_acc[h]/counts[h] for h in range(num_hours)]

    avg_rmse = float(np.mean(RMSE_list))
    avg_mae  = float(np.mean(MAE_list))
    avg_acc  = float(np.mean(ACC_list))
    avg_mse  = float(np.mean(MSE_list))
    avg_comp = float(np.mean(Comp_list))

    # -------------------------
    # 输出结果
    # -------------------------
    result_text = f"""
=== 持久性模型（Persistence Model）单日评估结果 ===
预测日期: {time}
-----------------------------------------------
RMSE(mean): {avg_rmse:.6f}
MAE(mean) : {avg_mae:.6f}
ACC(mean) : {avg_acc:.6f}
MSE(mean) : {avg_mse:.6f}
Composite Loss(mean): {avg_comp:.6f}
-----------------------------------------------
设备: {device}
"""
    print(result_text)
    with open(output_txt, "w", encoding="utf-8") as f:
        f.write(result_text)
    print(f"✅ 结果已保存到: {os.path.abspath(output_txt)}")

    # 返回结果字典（结构与原来类似）
    result_data = {
        "time": time,
        "samples": 24,
        "grid_size": f"{data.shape[2]}x{data.shape[3]}",
        "metrics": {
            "RMSE": {"name": "RMSE", "values": RMSE_list, "mean": avg_rmse},
            "MAE":  {"name": "MAE",  "values": MAE_list,  "mean": avg_mae},
            "MSE":  {"name": "MSE",  "values": MSE_list,  "mean": avg_mse},
            "ACC":  {"name": "ACC",  "values": ACC_list,  "mean": avg_acc},
            "CompositeLoss": {"name": "CompositeLoss", "values": Comp_list, "mean": avg_comp}
        }
    }

    return result_data


def evaluate_persistence_model_for_range_and_lt(
        data,
        start_time,
        end_time,
        lead_time,
        start_origin="2005-01-01 00",  # 根据npy文件来定
):
    """
    对 persistence 模型进行评估，返回该时间段评价信息 (MAE/RMSE/ACC/CompositeLoss)
    时间格式: "%Y-%m-%d %H"
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    fmt = "%Y-%m-%d %H"
    # 数据起始时间
    t0 = datetime.strptime(start_origin, fmt)
    # 将 start/end 时间转成索引
    t_start = datetime.strptime(start_time, fmt)
    t_end = datetime.strptime(end_time, fmt)
    start_idx = int((t_start - t0).total_seconds() // 3600)
    end_idx = int((t_end - t0).total_seconds() // 3600)

    if start_idx < 0 or end_idx >= data.shape[0]:
        raise ValueError("时间超出数据范围！")
    if end_idx <= start_idx:
        raise ValueError("结束时间必须大于开始时间")

    RMSE_list, MAE_list, ACC_list, Comp_list = [], [], [], []

    # 前移输入区间保证预测目标落在[start_date, end_date]
    start_pred = start_idx - lead_time
    end_pred = end_idx - lead_time

    # 保证索引不越界
    if start_pred < 0:
        raise ValueError(
            f"lead_time={lead_time} 太大，persistence模型前移后开始索引 {start_pred} 超出数据最早时间。请缩短时间段或减小 lead_time。")

    for pred_idx in range(start_pred, end_pred + 1):
        true_idx = pred_idx + lead_time

        y_pred_np = data[pred_idx:pred_idx + 1]  # 保留时间维度
        y_true_np = data[true_idx:true_idx + 1]

        y_pred = torch.from_numpy(y_pred_np).float().to(device)
        y_true = torch.from_numpy(y_true_np).float().to(device)

        # 指标计算
        RMSE_list.append(round(evaluation_metrics.weighted_rmse_torch(y_pred, y_true).mean().item(), 4))
        MAE_list.append(round(evaluation_metrics.weighted_mae_torch(y_pred, y_true).mean().item(), 4))
        ACC_list.append(round(evaluation_metrics.weighted_acc_torch(y_pred, y_true).mean().item(), 4))
        Comp_list.append(round(evaluation_metrics.composite_loss(y_pred, y_true).mean().item(), 4))

    result_data = {
        "lead_time": lead_time,
        "time_range": {
            "start_data": start_time,
            "end_data": end_time
        },
        "samples": len(RMSE_list),
        "metrics": {
            "RMSE": {"values": RMSE_list, "mean": round(float(np.mean(RMSE_list)), 3)},
            "MAE": {"values": MAE_list, "mean": round(float(np.mean(MAE_list)), 3)},
            "ACC": {"values": ACC_list, "mean": round(float(np.mean(ACC_list)), 3)},
            "CompositeLoss": {"values": Comp_list, "mean": round(float(np.mean(Comp_list)), 3)}
        }
    }

    return result_data
