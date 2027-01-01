# Shared Dockerfile with separate targets so the API image does not ship the
# worker's large CV/OCR dependency stack.

FROM python:3.12-slim AS api

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY services/api /app/services/api

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -e /app/services/api

ENV PBS_DATA_DIR=/data
EXPOSE 8000
CMD ["uvicorn", "pbs_api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]


FROM python:3.12-slim AS worker

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# System deps for OpenCV/Pillow.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgl1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY services/worker /app/services/worker
COPY services/api /app/services/api

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -e /app/services/worker -e /app/services/api

# Pre-download and cache the PaddleOCR ONNX detection/recognition models in the
# image so worker containers start quickly and deterministically offline.
RUN python -c "from pbs_spike.ocr import PaddleDigitOCR; PaddleDigitOCR()"

ENV PBS_DATA_DIR=/data
CMD ["python", "-m", "pbs_api.worker"]
