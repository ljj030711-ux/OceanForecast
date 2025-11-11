# coding: utf-8
from backend.extension import db


class ForecastTask(db.Model):
    __tablename__ = 'forecast_tasks'

    id = db.Column(db.Integer, primary_key=True)
    task_type = db.Column(db.String(20, 'utf8_bin'))
    element_type = db.Column(db.String(50, 'utf8_bin'))
    models_used = db.Column(db.JSON)
    start_date = db.Column(db.Date)
    end_date = db.Column(db.Date)
    forecast_date = db.Column(db.Date)
    status = db.Column(db.String(20, 'utf8_bin'))
    metrics_result = db.Column(db.JSON)
    created_at = db.Column(db.DateTime, server_default=db.FetchedValue())
    completed_at = db.Column(db.DateTime)
