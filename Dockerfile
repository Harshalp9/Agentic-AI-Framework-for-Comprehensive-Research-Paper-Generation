FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY requirements.lock ./
RUN pip install --upgrade pip && pip install --requirement requirements.lock
COPY . .
RUN useradd --create-home --uid 10001 paperforge \
    && mkdir -p uploads outputs \
    && chown -R paperforge:paperforge /app
USER paperforge
EXPOSE 8000 8501
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
