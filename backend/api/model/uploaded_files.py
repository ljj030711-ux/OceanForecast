# coding: utf-8
from backend.extension import db


class UploadedFile(db.Model):
    __tablename__ = 'uploaded_files'

    id = db.Column(db.Integer, primary_key=True)
    file_name = db.Column(db.String(255, 'utf8_bin'))
    file_type = db.Column(db.String(20, 'utf8_bin'))
    file_path = db.Column(db.String(500, 'utf8_bin'))
    file_size = db.Column(db.BigInteger)
    validation_status = db.Column(db.String(20, 'utf8_bin'))
    validation_message = db.Column(db.Text(collation='utf8_bin'))
    upload_time = db.Column(db.DateTime, server_default=db.FetchedValue())
