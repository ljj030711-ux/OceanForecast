import numpy as np
import torch
import torch.nn.functional as F


def normalize_metric(value, min_val=0.0, max_val=1.0, eps=1e-12):
    """
    保证指标在 [0,1] 范围内：
    - 若超出范围，则裁剪
    - 若为负数，则置0
    - 若超过1，则置1
    """
    return torch.clamp((value - min_val) / (max_val - min_val + eps), 0.0, 1.0)

# ----------------------------
# 辅助：生成纬度权重（torch tensor，和 y_pred 同 device/dtype）
# ----------------------------
def get_lat_weights_torch(height, device=None, dtype=torch.float32,
                          lat_min=29.25, lat_max=37.0):
    """
    height: 纬度点数（H）
    返回 shape (H,) 的权重 tensor（平均值为1）
    """
    lats = np.linspace(lat_min, lat_max, num=height, dtype=float, endpoint=True)
    weights = np.cos(np.deg2rad(lats))
    # 防止平均为0（理论上不可能）
    weights = weights / (weights.mean() + 1e-12)
    w = torch.tensor(weights, device=device, dtype=dtype)
    return w  # shape (H,)

# ----------------------------
# 修正版：加权 RMSE（返回每个通道的 RMSE 数组，torch tensor）
# Inputs:
#   y_pred, y_true: torch.Tensor, shape (T, C, H, W)
# ----------------------------
def weighted_rmse_torch(y_pred: torch.Tensor, y_true: torch.Tensor):
    assert y_pred.shape == y_true.shape
    T, C, H, W = y_pred.shape
    device = y_pred.device
    dtype = y_pred.dtype

    weights_lat = get_lat_weights_torch(H, device=device, dtype=dtype)
    w = weights_lat.view(1, 1, H, 1)

    rmse_per_channel = []
    for c in range(C):
        diff = y_pred[:, c:c+1, :, :] - y_true[:, c:c+1, :, :]
        mse_space = ((diff ** 2) * w).mean(dim=(-2, -1))
        rmse_t = torch.sqrt(mse_space + 1e-12)
        rmse_scalar = rmse_t.mean()
        rmse_per_channel.append(normalize_metric(rmse_scalar))  # 👈 强制归一化
    return torch.stack(rmse_per_channel).view(-1)


# ----------------------------
# 修正版：加权 MAE（返回每个通道的 MAE）
# ----------------------------
def weighted_mae_torch(y_pred: torch.Tensor, y_true: torch.Tensor):
    assert y_pred.shape == y_true.shape
    T, C, H, W = y_pred.shape
    device = y_pred.device
    dtype = y_pred.dtype

    weights_lat = get_lat_weights_torch(H, device=device, dtype=dtype)
    w = weights_lat.view(1, 1, H, 1)

    mae_list = []
    for c in range(C):
        diff = torch.abs(y_pred[:, c:c+1, :, :] - y_true[:, c:c+1, :, :])
        mae_t = (diff * w).mean(dim=(-2, -1))
        mae_scalar = mae_t.mean()
        mae_list.append(normalize_metric(mae_scalar))  # 👈 加入归一化
    return torch.stack(mae_list).view(-1)


def weighted_acc_torch(y_pred: torch.Tensor, y_true: torch.Tensor):
    assert y_pred.shape == y_true.shape
    T, C, H, W = y_pred.shape
    device = y_pred.device
    dtype = y_pred.dtype

    weights_lat = get_lat_weights_torch(H, device=device, dtype=dtype)
    w_hw = weights_lat.view(1, H, 1)

    acc_list = []
    for c in range(C):
        if T == 1:
            pred_flat = (y_pred[0, c, :, :] * w_hw).flatten()
            true_flat = (y_true[0, c, :, :] * w_hw).flatten()
            pred_flat -= pred_flat.mean()
            true_flat -= true_flat.mean()
            den = torch.sqrt(torch.sum(pred_flat**2) * torch.sum(true_flat**2) + 1e-12)
            num = torch.sum(pred_flat * true_flat)
            acc_val = num / den
        else:
            clim = y_true[:, c, :, :].mean(dim=0)
            a = y_true[:, c, :, :] - clim
            fa = y_pred[:, c, :, :] - clim
            a_prime = a - a.mean()
            fa_prime = fa - fa.mean()
            num = ((fa_prime * a_prime) * w_hw).sum()
            den = torch.sqrt(((fa_prime**2) * w_hw).sum() * ((a_prime**2) * w_hw).sum() + 1e-12)
            acc_val = num / den

        acc_val = (acc_val + 1.0) / 2.0  # 👈 线性归一化到 0~1
        acc_list.append(torch.clamp(acc_val, 0.0, 1.0))  # 👈 严格截断
    return torch.stack(acc_list).view(-1)



# ----------------------------
# 风向相关工具：角度由 u,v -> 度 (0..360)
# 输入 u,v shape: (T,H,W) or (H,W) or (N,H,W)
# ----------------------------
def angle_from_uv_torch(u: torch.Tensor, v: torch.Tensor):
    """
    返回角度范围 [0,360)
    使用 atan2(v, u)，结果转为度并映射到 [0,360)
    """
    ang = torch.atan2(v, u)  # radians, range -pi..pi
    ang_deg = ang * (180.0 / np.pi)
    ang_deg = ang_deg % 360.0  # map to [0,360)
    return ang_deg

def angular_diff_deg_torch(a_deg: torch.Tensor, b_deg: torch.Tensor):
    """
    计算最小角差，结果范围 [0,180]
    """
    diff = torch.abs(a_deg - b_deg) % 360.0
    diff = torch.minimum(diff, 360.0 - diff)
    return diff

# ----------------------------
# WDFA: 风向正确率（阈值 alpha 单位：度）
# 支持两种调用方式：
# 1) WDFA_alpha_torch(u_pred, v_pred, u_true, v_true, alpha)
#    - u_pred,... shape (T,H,W)
# 2) WDFA_alpha_torch(y_pred, y_true, alpha=22.5)  （y_pred shape (T,C,H,W), C>=2）
# 返回 单个百分比值（0..100）
# ----------------------------
def WDFA_alpha_torch(a, b=None, c=None, d=None, alpha=22.5):
    """
    Flexible WDFA:
    - If called with 5 args (u_pred, v_pred, u_true, v_true, alpha) -> uses them directly.
    - If called with 3 args (y_pred, y_true, alpha) -> extracts channels 0/1 as u/v.
    """
    # case: (y_pred, y_true, alpha=...)
    if b is not None and c is None and d is None:
        y_pred = a
        y_true = b
        if y_pred.ndim != 4 or y_true.ndim != 4:
            raise ValueError("y_pred/y_true must be (T,C,H,W) when calling WDFA_alpha_torch(y_pred,y_true,alpha=...)")
        if y_pred.shape[1] < 2:
            raise ValueError("y_pred must have at least 2 channels (u,v) for WDFA computation")
        u_pred = y_pred[:, 0, :, :]
        v_pred = y_pred[:, 1, :, :]
        u_true = y_true[:, 0, :, :]
        v_true = y_true[:, 1, :, :]
    # case: (u_pred, v_pred, u_true, v_true, alpha)
    elif (b is not None and c is not None and d is not None):
        u_pred, v_pred, u_true, v_true = a, b, c, d
    else:
        raise ValueError("WDFA_alpha_torch expects either (y_pred,y_true,alpha) or (u_pred,v_pred,u_true,v_true,alpha)")

    # 转角度并计算差
    pred_ang = angle_from_uv_torch(u_pred, v_pred)
    true_ang = angle_from_uv_torch(u_true, v_true)
    diff = angular_diff_deg_torch(pred_ang, true_ang)  # (T,H,W)
    total = diff.numel()
    cnt = torch.sum(diff < alpha).item()
    return 100.0 * cnt / float(total)

# ----------------------------
# SSIM 损失（PyTorch 版本，逐帧）
# ----------------------------
def gaussian_window(window_size=11, sigma=1.5, device=None, dtype=torch.float32):
    coords = torch.arange(window_size, dtype=dtype, device=device) - (window_size - 1) / 2.0
    g = torch.exp(-(coords ** 2) / (2 * sigma * sigma))
    g = g / g.sum()
    window = g[:, None] * g[None, :]  # 2D gaussian kernel
    return window

def ssim_frame(x: torch.Tensor, y: torch.Tensor, window, C1=0.01**2, C2=0.03**2):
    device = x.device
    dtype = x.dtype
    window = window.to(device=device, dtype=dtype)
    win = window.unsqueeze(0).unsqueeze(0)  # shape (1,1,ws,ws)

    x_b = x.unsqueeze(0).unsqueeze(0)
    y_b = y.unsqueeze(0).unsqueeze(0)

    mu_x = F.conv2d(x_b, win, padding=window.shape[0]//2)
    mu_y = F.conv2d(y_b, win, padding=window.shape[0]//2)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = F.conv2d(x_b * x_b, win, padding=window.shape[0]//2) - mu_x2
    sigma_y2 = F.conv2d(y_b * y_b, win, padding=window.shape[0]//2) - mu_y2
    sigma_xy = F.conv2d(x_b * y_b, win, padding=window.shape[0]//2) - mu_xy

    num = (2 * mu_xy + C1) * (2 * sigma_xy + C2)
    den = (mu_x2 + mu_y2 + C1) * (sigma_x2 + sigma_y2 + C2)
    ssim_map = num / (den + 1e-12)
    return ssim_map.mean()

def ssim_loss(speed_pred: torch.Tensor, speed_true: torch.Tensor, window_size=11):
    """
    speed_pred/true: (T,H,W) torch tensors
    返回 L_ssim = 1 - mean(ssim_per_frame)
    """
    T = speed_true.shape[0]
    device = speed_true.device
    dtype = speed_true.dtype
    window = gaussian_window(window_size, device=device, dtype=dtype)
    ssim_vals = []
    for t in range(T):
        s = ssim_frame(speed_true[t], speed_pred[t], window)
        ssim_vals.append(s)
    ssim_vals = torch.stack(ssim_vals).view(-1)
    return 1.0 - ssim_vals.mean()

# ----------------------------
# 角度损失
# ----------------------------
def angle_loss(u_pred, v_pred, u_true, v_true):
    pred_ang = angle_from_uv_torch(u_pred, v_pred)  # deg
    true_ang = angle_from_uv_torch(u_true, v_true)
    diff = angular_diff_deg_torch(pred_ang, true_ang)  # [0,180]
    diff_norm = diff / 180.0  # 归一化到 0~1
    return diff_norm.mean()


# ----------------------------
# 复合损失（LGlo + L_ssim + L_ang） - 保持原始实现
# ----------------------------
def composite_loss_uv(u_pred, v_pred, u_true, v_true, use_ssim=True):
    # L_glo: 平均平方误差
    diff_u = u_pred - u_true
    diff_v = v_pred - v_true
    L_glo = torch.mean(diff_u ** 2 + diff_v ** 2)  # 归一化

    # L_ssim 已经在 0~1
    speed_pred = torch.sqrt(u_pred ** 2 + v_pred ** 2)
    speed_true = torch.sqrt(u_true ** 2 + v_true ** 2)
    if use_ssim:
        try:
            L_ssim = ssim_loss(speed_pred, speed_true)
        except Exception:
            # fallback
            a = speed_true.view(speed_true.shape[0], -1)
            b = speed_pred.view(speed_pred.shape[0], -1)
            cors = []
            for t in range(a.shape[0]):
                at = a[t]
                bt = b[t]
                if torch.std(at) > 0 and torch.std(bt) > 0:
                    c = torch.corrcoef(torch.stack([at, bt]))[0, 1]
                else:
                    c = torch.tensor(0.0, device=at.device)
                cors.append(c)
            L_ssim = 1.0 - torch.stack(cors).mean()
    else:
        a = speed_true.view(speed_true.shape[0], -1)
        b = speed_pred.view(speed_pred.shape[0], -1)
        cors = []
        for t in range(a.shape[0]):
            at = a[t]
            bt = b[t]
            if torch.std(at) > 0 and torch.std(bt) > 0:
                c = torch.corrcoef(torch.stack([at, bt]))[0, 1]
            else:
                c = torch.tensor(0.0, device=at.device)
            cors.append(c)
        L_ssim = 1.0 - torch.stack(cors).mean()

    # L_ang: 归一化到 0~1
    L_ang = angle_loss(u_pred, v_pred, u_true, v_true)

    # 简单平均或加权组合
    return (L_glo + L_ssim + L_ang) / 3.0  # 结果大约在 0~1


# ----------------------------
# 新增：对 (T,C,H,W) 输入直接计算 composite_loss（内部拆 u/v）
# 返回 单个标量 tensor
# ----------------------------
def composite_loss(y_pred: torch.Tensor, y_true: torch.Tensor, use_ssim=True):
    if y_pred.ndim != 4 or y_true.ndim != 4:
        raise ValueError("composite_loss expects y_pred,y_true shape (T,C,H,W)")
    if y_pred.shape[1] < 2:
        raise ValueError("composite_loss requires at least 2 channels (u,v)")

    u_pred = y_pred[:, 0, :, :]
    v_pred = y_pred[:, 1, :, :]
    u_true = y_true[:, 0, :, :]
    v_true = y_true[:, 1, :, :]
    loss = composite_loss_uv(u_pred, v_pred, u_true, v_true, use_ssim=use_ssim)
    return torch.clamp(loss, 0.0, 1.0)  # 👈 最终安全限制

def weighted_acc_per_timestep(y_pred: torch.Tensor, y_true: torch.Tensor):
    """
    计算每个时间步的加权 ACC（Anomaly Correlation Coefficient）。

    输入:
        y_pred: Tensor, shape (T, C, H, W) - 预测值
        y_true: Tensor, shape (T, C, H, W) - 真实值
    输出:
        acc_list: list, 长度 T，每个元素是对应时间步的加权 ACC，范围 [0,1]
    """
    assert y_pred.shape == y_true.shape, "y_pred和y_true形状必须相同"
    T, C, H, W = y_pred.shape
    device = y_pred.device
    dtype = y_pred.dtype

    weights_lat = get_lat_weights_torch(H, device=device, dtype=dtype)
    w_hw = weights_lat.view(1, H, 1)

    acc_list = []
    for t in range(T):
        pred_t = y_pred[t]  # shape (C, H, W)
        true_t = y_true[t]  # shape (C, H, W)

        pred_flat = (pred_t * w_hw).sum(dim=0).flatten()
        true_flat = (true_t * w_hw).sum(dim=0).flatten()

        pred_flat -= pred_flat.mean()
        true_flat -= true_flat.mean()

        num = torch.sum(pred_flat * true_flat)
        den = torch.sqrt(torch.sum(pred_flat ** 2) * torch.sum(true_flat ** 2) + 1e-12)
        acc_val = num / den

        # 映射到 [0,1]
        acc_val = round(float(torch.clamp((acc_val + 1.0) / 2.0, 0.0, 1.0)), 4)
        acc_list.append(acc_val)

    return acc_list


def weighted_rmse_per_timestep(y_pred: torch.Tensor, y_true: torch.Tensor):
    """
    每个时间步的加权 RMSE，归一化到 [0,1]
    输入:
        y_pred, y_true: (T, C, H, W)
    输出:
        list, 长度 T，每个元素是对应时间步的加权 RMSE（归一化）
    """
    assert y_pred.shape == y_true.shape
    T, C, H, W = y_pred.shape
    weights_lat = get_lat_weights_torch(H, device=y_pred.device, dtype=y_pred.dtype)
    w_hw = weights_lat.view(1, H, 1)

    rmse_list = []
    for t in range(T):
        diff = y_pred[t] - y_true[t]
        diff_weighted = (diff ** 2 * w_hw).sum(dim=0)
        rmse = torch.sqrt(diff_weighted.mean() + 1e-12)
        rmse_list.append(float(rmse))

    max_val = max(rmse_list)
    rmse_list = [round(r / max_val, 4) for r in rmse_list]
    return rmse_list


def weighted_mae_per_timestep(y_pred: torch.Tensor, y_true: torch.Tensor):
    """
    每个时间步的加权 MAE，归一化到 [0,1]
    输入:
        y_pred, y_true: (T, C, H, W)
    输出:
        list, 长度 T，每个元素是对应时间步的加权 MAE（归一化）
    """
    assert y_pred.shape == y_true.shape
    T, C, H, W = y_pred.shape
    weights_lat = get_lat_weights_torch(H, device=y_pred.device, dtype=y_pred.dtype)
    w_hw = weights_lat.view(1, H, 1)

    mae_list = []
    for t in range(T):
        diff = torch.abs(y_pred[t] - y_true[t])
        diff_weighted = (diff * w_hw).sum(dim=0)
        mae = diff_weighted.mean()
        mae_list.append(float(mae))

    max_val = max(mae_list)
    mae_list = [round(m / max_val, 4) for m in mae_list]
    return mae_list


def weighted_mse_per_timestep(y_pred: torch.Tensor, y_true: torch.Tensor):
    """
    每个时间步的加权 MSE，归一化到 [0,1]
    输入:
        y_pred, y_true: (T, C, H, W)
    输出:
        list, 长度 T，每个元素是对应时间步的加权 MSE（归一化）
    """
    assert y_pred.shape == y_true.shape
    T, C, H, W = y_pred.shape
    weights_lat = get_lat_weights_torch(H, device=y_pred.device, dtype=y_pred.dtype)
    w_hw = weights_lat.view(1, H, 1)

    mse_list = []
    for t in range(T):
        diff = y_pred[t] - y_true[t]
        diff_weighted = (diff ** 2 * w_hw).sum(dim=0)
        mse = diff_weighted.mean()
        mse_list.append(float(mse))

    max_val = max(mse_list)
    mse_list = [round(m / max_val, 4) for m in mse_list]
    return mse_list

