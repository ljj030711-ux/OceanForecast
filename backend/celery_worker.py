# backend.celery_worker.py
# celery 启动入口
# 启动指令：
# worker/celery -A backend.celery_worker.celery worker --loglevel=info --pool=solo  （windows只支持单线程）
# beat/celery -A backend.celery_worker.celery beat --loglevel=info
import celery

from backend import create_app, init_celery
 # (1) 导入 Celery 实例
# 两个APP实例互不影响，因为它们运行在不同的进程空间中。
# 它们的配置来自同一个 config.py，所以环境是一致的。
# 只是实例对象不同，但逻辑一致。这两个进程之间内存完全隔离。
# Worker 进程根本拿不到 Flask 主进程里的 app 实例。
# 👉 所以必须在 celery_worker.py 中重新调用 create_app()
# 来构建一个新的 Flask 上下文环境（数据库配置、应用上下文等），
# 否则 Celery 里的任务运行时就拿不到 db、config、redis_client 等依赖。
flask_app = create_app('default')  # (2) 立即调用 create_app 来配置 Celery 实例
init_celery(flask_app)  # (3) 再次绑定 Celery 与 Flask
app = celery
