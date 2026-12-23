# Hugging Face Docker Space for TRACE-pCR Modeling Agent (FastAPI + Web UI)
FROM python:3.11-slim

# Create non-root user required by Hugging Face Spaces
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR $HOME/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY --chown=user trace_pcr_modeling ./trace_pcr_modeling
COPY --chown=user web ./web
COPY --chown=user api.py .
COPY --chown=user app.py .

RUN mkdir -p $HOME/app/logs

EXPOSE 7860

CMD ["sh", "-c", "uvicorn api:app --host 0.0.0.0 --port ${PORT:-7860}"]
