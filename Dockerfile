FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    EMBEDDING_BACKEND=fastembed \
    RERANKER_ENABLED=false \
    DEMO_MODE=true \
    CHROMA_DIR=/home/user/app/chroma_db \
    UPLOAD_DIR=/home/user/app/data/uploads \
    FASTEMBED_CACHE_PATH=/home/user/app/.cache/fastembed \
    HF_HOME=/home/user/app/.cache/huggingface

RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt

COPY app ./app
COPY scripts ./scripts
COPY data/sample_docs ./data/sample_docs

RUN mkdir -p /home/user/app/chroma_db \
             /home/user/app/data/uploads \
             /home/user/app/.cache/fastembed \
             /home/user/app/.cache/huggingface \
    && chown -R user:user /home/user/app

USER user

RUN python scripts/build_index.py

EXPOSE 10000

CMD uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-10000}
