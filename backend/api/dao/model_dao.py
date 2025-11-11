from backend.extension import db
from backend.api.model.forecast_models import ForecastModel

class ModelDAO:

    @staticmethod
    def get_all_available():
        # 返回SELECT * FROM models WHERE status = 'available'查询的列表，元素是ORM模型对象实例
        return ForecastModel.query.filter_by(model_name="LinearRegression").all()


