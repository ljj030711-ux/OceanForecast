# coding: utf-8
from backend.extension import db


class ForecastModel(db.Model):
    __tablename__ = 'forecast_models'

    id = db.Column(db.Integer, primary_key=True)
    model_name = db.Column(db.String(100, 'utf8_bin'), nullable=False, unique=True)
    element_type = db.Column(db.String(50, 'utf8_bin'))
    model_version = db.Column(db.String(20, 'utf8_bin'))
    model_file_path = db.Column(db.String(255, 'utf8_bin'))
    input_shape = db.Column(db.JSON)
    output_shape = db.Column(db.JSON)
    forecast_hours = db.Column(db.Integer)
    is_active = db.Column(db.Integer, server_default=db.FetchedValue())
    created_at = db.Column(db.DateTime, server_default=db.FetchedValue())
