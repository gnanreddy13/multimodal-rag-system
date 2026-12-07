# One image for the worker and the Streamlit app (docker-compose picks the command).
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# CPU-only torch first: the default Linux wheel pulls ~2 GB of CUDA libraries we don't need
RUN pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install -r requirements.txt

# bake the embedding model into the image so containers start without downloading it
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

COPY *.py ./
COPY .streamlit/config.toml .streamlit/config.toml

CMD ["python", "worker.py"]
