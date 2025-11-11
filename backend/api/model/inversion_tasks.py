# coding: utf-8
from backend.extension import db


class InversionTask(db.Model):
    __tablename__ = 'inversion_tasks'

    id = db.Column(db.Integer, primary_key=True)
    input_variables = db.Column(db.JSON)
    target_date = db.Column(db.Date)
    depth_range = db.Column(db.String(50, 'utf8_bin'))
    output_file_path = db.Column(db.String(500, 'utf8_bin'))
    status = db.Column(db.String(20, 'utf8_bin'))
    created_at = db.Column(db.DateTime, server_default=db.FetchedValue())
