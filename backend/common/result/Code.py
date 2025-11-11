from enum import Enum


class ErrorCode(Enum):
    SUCCESS = (200, "操作成功")
    FAILED = (501, "操作失败")
    UNAUTHORIZED = (401, "未授权")
    FORBIDDEN = (403, "无权限访问")
    NOT_FOUND = (404, "资源不存在")
    SERVER_ERROR = (500, "服务器内部错误")

    def __init__(self, code, message):
        self._code = code
        self._message = message

    @property
    def code(self):
        return self._code

    @property
    def message(self):
        return self._message





