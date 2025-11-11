class ForecastService:
    """
    ForecastService 用于管理和评估多个海洋环境预报模型的性能。
    """

    def __init__(self):
        self.model_loader = ModelLoader()
        self.data_processor = DataProcessor()

    def evaluate_models(self, element_type, start_date, end_date, models):
        """
        评估多个模型在指定时间段的性能。

        Args:
            element_type (str): 预报要素类型（如 'temperature', 'salinity', 'wave_height'）
            start_date (str): 预测起始日期
            end_date (str): 预测结束日期
            models (list[str]): 待评估的模型名称列表

        Returns:
            dict: 每个模型对应的评估指标结果
        """
        results = {}

        # 获取真实观测数据
        observations = self.data_processor.get_observations(
            element_type, start_date, end_date
        )

        for model_name in models:
            model = self.model_loader.load_model(model_name, element_type)
            predictions = model.predict(start_date, end_date)
            metrics = self.calculate_metrics(predictions, observations)
            results[model_name] = metrics

        return results

    def calculate_metrics(self, predictions, observations):
        """
        计算模型预测结果的性能指标。

        Args:
            predictions (np.ndarray): 模型预测结果
            observations (np.ndarray): 真实观测数据

        Returns:
            dict: 包含 RMSE, MAE, SSIM, ACC 的评估结果
        """
        return {
            "rmse": calculate_rmse(predictions, observations),
            "mae": calculate_mae(predictions, observations),
            "ssim": calculate_ssim(predictions, observations),
            "acc": calculate_acc(predictions, observations),
        }
