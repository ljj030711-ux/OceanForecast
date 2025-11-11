import numpy as np
import torch

from backend.api.util import evaluation_metrics


class GetMetrics:
    path = '/home/jiangjianhai/time_series_forecasting/KBS-MAD/results/Fre=0/test_results.npz'

    predictions = np.load(path)['predictions'].astype(np.float32)
    targets = np.load(path)['targets'].astype(np.float32)
    print(predictions.shape)
    print(targets.shape)

    w_true = np.sqrt(predictions[:, :, 0, :, :] ** 2 + predictions[:, :, 1, :, :] ** 2)
    w_pred = np.sqrt(targets[:, :, 0, :, :] ** 2 + targets[:, :, 1, :, :] ** 2)
    print(w_true.shape)
    print(w_pred.shape)
    w_true = w_true[:,:,None,:,:]
    w_pred = w_pred[:,:,None,:,:]

    for i in range(min(24, w_pred.shape[1])):
        try:
            print(f"====== 时间步 {i+1} ======")
            print('RMSE:', evaluation_metrics.weighted_rmse(torch.tensor(w_pred[:,i,:,:,:]),torch.tensor(w_true[:,i,:,:,:])))
            print('MAE: ', evaluation_metrics.weighted_mae(torch.tensor(w_pred[:,i,:,:,:]), torch.tensor(w_true[:,i,:,:,:])))
            print('ACC: ', evaluation_metrics.weighted_acc(torch.tensor(w_pred[:,i,:,:,:]),torch.tensor(w_true[:,i,:,:,:])))
        except Exception as e:
            print(f"计算指标失败: {e}")
            break