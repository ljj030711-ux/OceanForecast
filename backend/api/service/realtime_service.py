import json
import random
from datetime import datetime
import os
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn

from backend.api.service import draw_wind_map
from backend.api.service.draw_mae import draw_mae_comparison
from backend.api.util import evaluation_metrics
from backend.resources.models import persistent_model, SimVP_Model, ConvLSTM_Model
from backend.resources.modules import ConvLSTMCell


class RealtimeService:

    @staticmethod
    def get_available_models():
        # TODO: 这里调用数据库/配置中心，返回支持的模型
        return ["Model_A", "Model_B", "Model_C"]

    @staticmethod
    def run_prediction(element, model, date):
        # TODO: 调用模型计算，写入数据库
        return 123  # 假设返回一个任务ID

    @staticmethod
    def evaluate_model(mode, params):
        # TODO: 根据 mode 做性能评估
        return {"mode": mode, "score": 0.87}

    @staticmethod
    def get_result(result_id):
        # TODO: 查询数据库，返回结果
        return {"id": result_id, "element": "wind", "values": [1, 2, 3]}

    @staticmethod
    def get_visualization(result_id):
        # TODO: 返回动态可视化需要的数据
        return {"id": result_id, "chart": "base64image_or_json"}

    @staticmethod
    def get_loss_by_data_range(start_date, end_date, model_ids):
        result_json = persistent_model.evaluate_persistence_model_torch_by_range(
            r"D:\Code\Python\oceanSTforecast\backend\resources\data\npy\south_ocean_2005to2024.npy",
            start_date,
            end_date
        )
        models = ["persistent", "ConvLSTM", "E3DLSTM", "SimVP"]
        all_pairs = {m: result_json for m in models}
        return all_pairs

    @staticmethod
    def get_loss_by_data_single(time, model_ids):
        return persistent_model.evaluate_persistence_model_torch_by_single(
            r"D:\Code\Python\oceanSTforecast\backend\resources\data\npy\south_ocean_2005to2024.npy",
            time
        )

    @staticmethod
    def get_wind_map_range(start_date, end_date, model_ids):
        result_json = persistent_model.evaluate_persistence_model_torch_by_range(
            r"D:\Code\Python\oceanSTforecast\backend\resources\data\npy\south_ocean_2005to2024.npy",
            start_date,
            end_date
        )
        npz_file = result_json.get("npz_path")
        if not npz_file:
            raise ValueError("返回结果中没有 npz_path")
        result_json = draw_wind_map.draw_and_save(
            npz_file,
            list(range(24))
        )
        models = ["persistent_list", "ConvLSTM_list", "E3DLSTM_list", "SimVP_list"]
        other_pairs = {m: result_json["predicts_list"] for m in models}
        all_pairs = {
                        "targets_list": result_json["targets_list"]
                    } | other_pairs
        return all_pairs

    @staticmethod
    def init_wind_map_use_latest_date(folder_path: str):
        """
            在指定文件夹中查找最新的 persistence_result_XXXX.npz 文件
            命名示例：
                persistence_result_2024-12-08 18_2024-12-29 18.npz
                persistence_result_2024-10-16 00_2024-10-25 00.npz
            返回：最新文件的完整路径（str），若未找到则返回 None
            """
        pattern = re.compile(
            r"persistence_result_(\d{4}-\d{2}-\d{2} \d{2})_(\d{4}-\d{2}-\d{2} \d{2})\.npz$"
        )
        latest_file = None
        latest_end_time = None

        for fname in os.listdir(folder_path):
            match = pattern.match(fname)
            if match:
                start_str, end_str = match.groups()
                try:
                    end_time = datetime.strptime(end_str, "%Y-%m-%d %H")
                except ValueError:
                    continue

                if latest_end_time is None or end_time > latest_end_time:
                    latest_end_time = end_time
                    latest_file = os.path.join(folder_path, fname)

        result_json = draw_wind_map.draw_and_save(
            latest_file,
            list(range(24))
        )
        models = ["persistent_list", "ConvLSTM_list", "E3DLSTM_list", "SimVP_list"]
        other_pairs = {m: result_json["predicts_list"] for m in models}
        all_pairs = {
                        "targets_list": result_json["targets_list"]
                    } | other_pairs
        return all_pairs

    @staticmethod
    def get_column_diagram(start_date, end_date, model_ids, lead_times):
        """
        返回结构：
        {
            "lead_time1": {
                "persistent": {"MAE": ..., "RMSE": ..., "ACC": ..., "CompositeLoss": ...},
                "ConvLSTM": {...},
                ...
            },
            "lead_time2": {...}
        }
        """
        all_pairs = {}

        # 一次性加载所有模型数据
        model_data = {}
        for model in model_ids:
            # TODO 其他模型暂未开发
            npy_path = r'C:\Users\28198\Desktop\era5data\npy\era5_2005-2021.npy'
            model_data[model] = np.load(npy_path)  # shape (T, C, H, W)

        # 遍历每个 lead_time
        for lt in lead_times:
            print(f"开始计算 lt={lt} 时各模型在{start_date}到{end_date}预测的各指标")

            all_pairs[str(lt)] = {}

            for model in model_ids:
                data = model_data[model]
                # TODO 其他模型暂未开发
                result_data = persistent_model.evaluate_persistence_model_for_range_and_lt(
                    data, start_date, end_date, lead_time=lt
                )
                # 只保留各指标平均值
                metrics_avg = {metric: metric_dict["mean"]
                               for metric, metric_dict in result_data["metrics"].items()}

                all_pairs[str(lt)][model] = metrics_avg

        return all_pairs

    @staticmethod
    def iterative_forecast_simVP(real_data, input_steps=24, pred_steps=24, total_pred_steps=72, device='cuda'):
        """
        通过滚动预测多步未来风速。
        :param model: 已训练的模型
        :param real_data: tensor (T, 2, 32, 32)，真实观测数据
        :param input_steps: 每次模型输入的时间步（例如24）
        :param pred_steps: 模型每次输出的时间步（例如24）
        :param total_pred_steps: 希望最终预测的时间长度（例如72）
        :return: predictions: tensor (total_pred_steps, 2, 32, 32)
        """
        model = SimVP_Model([24, 2, 32, 32])
        checkpoint = torch.load(r"D:\Code\Python\oceanSTforecast\backend\resources\pth\simVP.pth",
                                map_location=device,
                                weights_only=False)
        state_dict = checkpoint['state_dict']
        state_dict = {k.replace('model.', ''): v for k, v in state_dict.items()}
        model = model.to(device)
        model.load_state_dict(state_dict)
        model.eval()

        predictions = []
        input_seq = real_data[:input_steps].unsqueeze(0).to(device)

        n_rounds = total_pred_steps // pred_steps
        remainder = total_pred_steps % pred_steps  # 多余的时间步

        with torch.no_grad():
            for i in range(n_rounds):
                pred = model(input_seq)  # (1, pred_steps, 2, 32, 32)
                predictions.append(pred.squeeze(0).cpu())
                input_seq = pred  # 下一轮输入为预测结果

            # 如果还有余数，再预测一次，取前 remainder 步
            if remainder > 0:
                pred = model(input_seq)
                predictions.append(pred.squeeze(0)[:remainder].cpu())

        predictions = torch.cat(predictions, dim=0)  # (total_pred_steps, 2, 32, 32)
        return predictions

    def iterative_forecast_ConvLSTM(real_data, input_steps=24, pred_steps=24, total_pred_steps=72,
                                    device='cuda'):
        """
        通过滚动预测多步未来风速。
        :param real_data: tensor (T, 2, 32, 32)，真实观测数据
        :param ConvLSTM_Model: ConvLSTM模型类
        :param input_steps: 每次模型输入的时间步（例如24）
        :param pred_steps: 模型每次输出的时间步（例如24）
        :param total_pred_steps: 希望最终预测的时间长度（例如72）
        :return: predictions: tensor (total_pred_steps, 2, 32, 32)
        """

        configs_dict = {
            "in_shape": [input_steps, 2, 32, 32],
            "patch_size": 4,
            "filter_size": 5,
            "stride": 1,
            "layer_norm": 0,
            "reverse_scheduled_sampling": 0,
            "scheduled_sampling": 1,
            "sampling_stop_iter": 50000,
            "sampling_start_value": 1.0,
            "sampling_changing_rate": 0.00002,
            "r_sampling_step_1": 25000,
            "r_sampling_step_2": 50000,
            "r_exp_alpha": 5000,
            "pre_seq_length": input_steps,
            "aft_seq_length": pred_steps,
            "total_length": input_steps + pred_steps
        }
        configs = SimpleNamespace(**configs_dict)

        # 定义模型结构参数
        num_hidden = [128, 128, 128, 128]
        num_layers = len(num_hidden)

        # 初始化模型
        model = ConvLSTM_Model(num_layers=num_layers, num_hidden=num_hidden, configs=configs)
        checkpoint = torch.load(r"D:\Code\Python\oceanSTforecast\backend\resources\pth\ConvLSTM.pth",
                                map_location=device,
                                weights_only=False)
        state_dict = {k.replace('model.', ''): v for k, v in checkpoint['state_dict'].items()}
        model.load_state_dict(state_dict)
        model.to(device).eval()

        # 定义patch嵌入和恢复函数
        def patch_embed(x, patch_size):
            """将图像分割为patch并展平到通道维度"""
            B, T, H, W, C = x.shape
            # 将图像分割为patch
            x = x.view(B, T, H // patch_size, patch_size, W // patch_size, patch_size, C)
            x = x.permute(0, 1, 2, 4, 3, 5, 6).contiguous()
            x = x.view(B, T, H // patch_size, W // patch_size, patch_size * patch_size * C)
            return x

        def patch_recover(x, patch_size, C):
            """从patch恢复原始图像"""
            B, T, H, W, _ = x.shape
            x = x.view(B, T, H, W, patch_size, patch_size, C)
            x = x.permute(0, 1, 2, 4, 3, 5, 6).contiguous()
            x = x.view(B, T, H * patch_size, W * patch_size, C)
            return x

        predictions = []

        # 将real_data从 (T, 2, 32, 32) 转换为 (T, 32, 32, 2)
        real_data_reshaped = real_data.permute(0, 2, 3, 1).contiguous()

        # 初始化输入序列
        input_seq = real_data_reshaped[:input_steps].unsqueeze(0).to(device)  # (1, input_steps, 32, 32, 2)

        n_rounds = total_pred_steps // pred_steps
        remainder = total_pred_steps % pred_steps  # 多余的时间步

        with torch.no_grad():
            for i in range(n_rounds):
                # 对输入进行patch嵌入
                input_patched = patch_embed(input_seq, configs.patch_size)

                # 创建mask_true，在推理模式下全部设为0（不使用真实值）
                batch_size = input_patched.shape[0]
                total_length = input_steps + pred_steps - 1
                mask_true = torch.zeros(batch_size, total_length,
                                        input_patched.shape[2], input_patched.shape[3],
                                        input_patched.shape[4]).to(device)

                # 创建完整的frames_tensor，包含输入序列和占位符
                dummy_frames = torch.zeros(batch_size, total_length + 1,
                                           input_patched.shape[2], input_patched.shape[3],
                                           input_patched.shape[4]).to(device)
                dummy_frames[:, :input_steps] = input_patched  # 只设置输入部分

                # 调用模型
                pred_patched, _ = model(dummy_frames, mask_true, return_loss=False)
                # pred_patched的形状: (1, pred_steps, H//patch_size, W//patch_size, patch_size*patch_size*C)

                # 恢复patch到原始图像
                pred = patch_recover(pred_patched, configs.patch_size, 2)

                # 只取预测部分
                pred_part = pred[:, -pred_steps:]
                predictions.append(pred_part.squeeze(0).cpu())

                # 更新输入序列：使用预测结果作为下一轮的输入
                input_seq = pred_part  # (1, pred_steps, 32, 32, 2)

            # 如果还有余数，再预测一次，取前 remainder 步
            if remainder > 0:
                # 对输入进行patch嵌入
                input_patched = patch_embed(input_seq, configs.patch_size)

                batch_size = input_patched.shape[0]
                total_length = input_steps + pred_steps - 1
                mask_true = torch.zeros(batch_size, total_length,
                                        input_patched.shape[2], input_patched.shape[3],
                                        input_patched.shape[4]).to(device)

                dummy_frames = torch.zeros(batch_size, total_length + 1,
                                           input_patched.shape[2], input_patched.shape[3],
                                           input_patched.shape[4]).to(device)
                dummy_frames[:, :input_steps] = input_patched

                pred_patched, _ = model(dummy_frames, mask_true, return_loss=False)
                pred = patch_recover(pred_patched, configs.patch_size, 2)
                pred_part = pred[:, :remainder]
                predictions.append(pred_part.squeeze(0).cpu())

        predictions = torch.cat(predictions, dim=0)  # (total_pred_steps, 32, 32, 2)

        # 调整维度顺序为 (total_pred_steps, 2, 32, 32)
        predictions = predictions.permute(0, 3, 1, 2).contiguous()

        return predictions

    @staticmethod
    def evaluate_and_get_line_diagram(start_date, days, model_ids, iteration, input_steps=24):
        """
        从npy数据文件中按日期截取初始输入，使用SimVP模型迭代预测未来N天风速。
        :param npy_path: ERA5数据路径，例如 './data/era5_wind_south_ocean.npy'
        :param start_date: 起始日期字符串，例如 '2024-10-12'
        :param days: 预测天数（1天=24小时）
        :return: 预测结果张量 (days*24, 2, 32, 32)
        """
        npy_path = r"D:\Code\Python\oceanSTforecast\backend\resources\data\npy\south_ocean_2005to2024.npy"
        data = np.load(npy_path)  # shape: (175320, 2, 32, 32)
        data = torch.tensor(data, dtype=torch.float32)

        start_time = pd.Timestamp("2005-01-01 00")
        full_index = pd.date_range(start_time, periods=data.shape[0], freq="H")

        # 找到start_date对应的索引
        start_idx = np.where(full_index == pd.Timestamp(start_date + " 00"))[0]
        if len(start_idx) == 0:
            raise ValueError(f"❌ 无法在数据中找到日期 {start_date}")
        start_idx = start_idx[0]

        # 截取起始日期的24小时作为真实输入
        real_data = data[start_idx: start_idx + input_steps]
        total_pred_steps = days * 24
        # 截取对应的真实未来值 y_true
        y_true = data[start_idx + input_steps: start_idx + input_steps + total_pred_steps]

        # ----------------- SimVP 预测 -----------------
        y_pred_simVP = __class__.iterative_forecast_simVP(real_data, 24, 24, total_pred_steps)

        # ----------------- Persistence 预测 -----------------
        # persistence: 每个时间步的预测等于输入序列最后一个时间步
        last_input = real_data[-1].unsqueeze(0)  # shape (1, C, H, W)
        y_pred_persistent = last_input.repeat(total_pred_steps, 1, 1, 1)  # shape (total_pred_steps, C, H, W)

        # ----------------- ConvLSTM 预测 -----------------
        y_pred_ConvLSTM = __class__.iterative_forecast_ConvLSTM(real_data, 24, 24, total_pred_steps)

        # SimVP 指标计算
        metrics_simVP = {
            "ACC": evaluation_metrics.weighted_acc_per_timestep(y_pred_simVP, y_true),
            "RMSE": evaluation_metrics.weighted_rmse_per_timestep(y_pred_simVP, y_true),
            "MAE": evaluation_metrics.weighted_mae_per_timestep(y_pred_simVP, y_true),
            "MSE": evaluation_metrics.weighted_mse_per_timestep(y_pred_simVP, y_true)
        }

        # persistence 指标计算
        metrics_persistent = {
            "ACC": evaluation_metrics.weighted_acc_per_timestep(y_pred_persistent, y_true),
            "RMSE": evaluation_metrics.weighted_rmse_per_timestep(y_pred_persistent, y_true),
            "MAE": evaluation_metrics.weighted_mae_per_timestep(y_pred_persistent, y_true),
            "MSE": evaluation_metrics.weighted_mse_per_timestep(y_pred_persistent, y_true)
        }

        # ConvLSTM 指标计算
        metrics_ConvLSTM = {
            "ACC": evaluation_metrics.weighted_acc_per_timestep(y_pred_ConvLSTM, y_true),
            "RMSE": evaluation_metrics.weighted_rmse_per_timestep(y_pred_ConvLSTM, y_true),
            "MAE": evaluation_metrics.weighted_mae_per_timestep(y_pred_ConvLSTM, y_true),
            "MSE": evaluation_metrics.weighted_mse_per_timestep(y_pred_ConvLSTM, y_true)
        }

        # 封装 JSON
        metrics_json = {
            "simVP": metrics_simVP,
            "persistent": metrics_persistent,
            "ConvLSTM": metrics_ConvLSTM
        }

        # ---------------- 保存 npz ----------------
        save_dir = r"D:\Code\Python\oceanSTforecast\backend\resources\data\npz"
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f"south_ocean_mae_compare_{start_date}.npz")

        np.savez_compressed(
            save_path,
            era5=y_true.numpy(),
            simvp=y_pred_simVP.numpy(),
            persistent=y_pred_persistent.numpy(),
            convlstm=y_pred_ConvLSTM.numpy(),
        )

        print(f"✅ 保存完成: {save_path}")
        print(f"包含键: 'era5', 'simvp', 'persistent','ConvLSTM'")
        print(f"shape = {y_true.shape}")

        return metrics_json

    @staticmethod
    def get_mae_map_randomday(start_date, max_days):
        if max_days < 1:
            raise ValueError("max_days 必须 >= 1")

        # 🟢 如果 start_date 是字符串，则自动转成 datetime 对象
        if isinstance(start_date, str):
            try:
                start_date = datetime.strptime(start_date, "%Y-%m-%d")
            except ValueError:
                raise ValueError("start_date 必须是 datetime 对象或格式为 'YYYY-MM-DD' 的字符串")

        # 随机选取天数
        day = random.randint(1, max_days)

        # 计算小时区间
        start_hour = (day - 1) * 24
        end_hour = day * 24 - 1
        hour_list = list(range(start_hour, end_hour + 1))

        print(
            f"随机选择第 {day} 天 ({start_date.strftime('%Y-%m-%d')} + {day - 1}天) → 小时区间 {start_hour}-{end_hour}")

        # 🟢 根据 start_date 生成 npz 文件路径
        npz_filename = f"south_ocean_mae_compare_{start_date.strftime('%Y-%m-%d')}.npz"
        npz_path = rf"D:\Code\Python\oceanSTforecast\backend\resources\data\npz\{npz_filename}"

        # 调用你的绘图函数
        results = draw_mae_comparison(
            npz_path=npz_path,
            time_idx=hour_list,
            output_dir=r"D:\Code\Python\oceanSTforecast\backend\resources\image",
            coastline_resolution='10m',
            grid_interval=2.0,
            coastline_color='red',
            coastline_width=1.2,
            output_basename="south_china_sea_mae_comparison"
        )

        print("✅ MAE对比图生成完成！")
        print(f"SimVP MAE图像数量: {len(results.get('simvp_mae_list', []))}")
        print(f"Persistence MAE图像数量: {len(results.get('persistence_mae_list', []))}")
        print(f"ConvLSTM MAE图像数量: {len(results.get('convlstm_mae_list', []))}")

        return results
