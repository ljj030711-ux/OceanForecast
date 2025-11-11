# coding: utf-8
from backend.extension import db

class DataSource(db.Model):
    __tablename__ = 'data_sources'

    id = db.Column(db.Integer, primary_key=True)
    source_name = db.Column(db.String(100, 'utf8_bin'))
    source_type = db.Column(db.String(50, 'utf8_bin'))
    base_url = db.Column(db.String(255, 'utf8_bin'))
    last_download_date = db.Column(db.Date)
    next_scheduled_download = db.Column(db.DateTime)
    status = db.Column(db.String(20, 'utf8_bin'))
