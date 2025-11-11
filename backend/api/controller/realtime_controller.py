from flasgger import swag_from
from flask import Blueprint, request, Flask

from backend.api.service import realtime_service
from backend.api.service.realtime_service import RealtimeService
from backend.common.result.Result import Result

realtime_bp = Blueprint("realtime", __name__)


@realtime_bp.route("/models", methods=["GET"])
@swag_from("../../colors.yml")
def get_models():
    """
       获取可选模型列表（mock数据）
       """
    models = [
        {"id": 1, "name": "persistence"},
        {"id": 2, "name": "ConvLSTM"},
        {"id": 3, "name": "E3DLSTM"},
        {"id": 4, "name": "SimVP"},
    ]
    return Result.success(data=models)


@realtime_bp.route("/predict", methods=["POST"])
def predict():
    return Result.success()


@realtime_bp.route("/evaluate", methods=["POST"])
def evaluate():
    return Result.success()


# 获取预报结果
@realtime_bp.route("/results/<int:result_id>", methods=["GET"])
def get_results(result_id):
    return Result.success()


# 获取可视化数据
@realtime_bp.route("/visualization/<int:result_id>", methods=["GET"])
def get_visualization(result_id):
    return Result.success()


@realtime_bp.route("/evaluate/range", methods=["POST"])
@swag_from("../../colors.yml")
def evaluate_by_range():
    data = request.get_json()
    start_date = data['startDate']
    end_date = data['endDate']
    model_ids = data['modelIds']
    result = RealtimeService.get_loss_by_data_range(start_date, end_date, model_ids)
    return Result.success(result)


@realtime_bp.route("/evaluate/single", methods=["POST"])
@swag_from("../../colors.yml")
def evaluate_by_single():
    data = request.get_json()
    time = data['date']
    model_ids = data['modelIds']
    result = RealtimeService.get_loss_by_data_single(time, model_ids)
    return Result.success(result)


@realtime_bp.route("/image/windMap/range", methods=["POST"])
@swag_from("../../colors.yml")
def get_image_wind_map_by_range():
    data = request.get_json()
    start_date = data['startDate']
    end_date = data['endDate']
    model_ids = data['modelIds']
    result = RealtimeService.get_wind_map_range(start_date, end_date, model_ids)
    return Result.success(result)


@realtime_bp.route("/image/windMap/init", methods=["GET"])
@swag_from("../../colors.yml")
def get_latest_wind_map():
    return Result.success(
        RealtimeService.init_wind_map_use_latest_date(r"D:\Code\Python\oceanSTforecast\backend\resources\data\npz"))


@realtime_bp.route("/image/columm", methods=["POST"])
@swag_from("../../colors.yml")
def get_column_diagram():
    data = request.get_json()
    start_date = data['startDate']
    end_date = data['endDate']
    model_ids = data['modelIds']
    lead_times = data['lts']
    result = RealtimeService.get_column_diagram(start_date, end_date, model_ids, lead_times)
    return Result.success(result)


@realtime_bp.route("/evaluate/line", methods=["POST"])
@swag_from("../../colors.yml")
def get_line_diagram_of_next_fews_days_forecast():
    data = request.get_json()
    start_date = data['startDate']
    days = data['days']
    model_ids = data['modelIds']
    iteration = data['iteration']
    result = RealtimeService.evaluate_and_get_line_diagram(start_date, days, model_ids, iteration)
    return Result.success(result)

@realtime_bp.route("/image/maeMap/randomday", methods=["POST"])
@swag_from("../../colors.yml")
def get_image_mae_map_by_randomay():
    data = request.get_json()
    start_date = data['startDate']
    max_days = data['maxDays']
    result = RealtimeService.get_mae_map_randomday(start_date,max_days)
    return Result.success(result)
