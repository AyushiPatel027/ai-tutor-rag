FROM python:3.12-slim

WORKDIR /app

# ffmpeg is used by faster-whisper/edge-tts for decoding/encoding non-wav audio.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# torch's default PyPI wheel drags in multi-GB nvidia-cu* CUDA/cuDNN packages even on a
# CPU-only box with no GPU; installing from the CPU-only index avoids that entirely.
RUN pip install --no-cache-dir --default-timeout=180 --retries 8 \
    torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir --default-timeout=180 --retries 8 -r requirements.txt

COPY . .

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
