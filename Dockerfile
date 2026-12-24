FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src:/app \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN useradd --create-home --uid 1000 rekrutin

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-deps -r requirements.txt

COPY shared/ shared/
COPY src/rekrutin/ src/rekrutin/
COPY app/ app/
COPY models/model.pkl models/model.json models/

USER rekrutin

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/health', timeout=4)"]

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
