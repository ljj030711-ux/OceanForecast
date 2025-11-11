# run.py
from backend import create_app
from backend.extension import celery

app = create_app("default")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
