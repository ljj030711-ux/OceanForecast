from flask import jsonify

from backend.common.result.Code import ErrorCode


class Result:
    def __init__(self, code, msg, data=None):
        self.code = code
        self.msg = msg
        self.data = data if data is not None else {}

    @staticmethod
    def success(data=None):
        """成功响应"""
        return jsonify({
            "code": ErrorCode.SUCCESS.code,
            "msg": ErrorCode.SUCCESS.message,
            "data": data if data is not None else {}
        })

    @staticmethod
    def failed(error: "ErrorCode", data=None):
        """失败响应"""
        return jsonify({
            "code": error.code,
            "msg": error.message,
            "data": data if data is not None else {}
        })



