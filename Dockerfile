FROM python:3.12-slim-bookworm

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV HOME=/tmp HF_HOME=/tmp/hf MPLCONFIGDIR=/tmp/mpl XDG_CACHE_HOME=/tmp/cache TORCH_HOME=/tmp/torch NUMBA_CACHE_DIR=/tmp/numba

COPY requirements-lock.txt ./

RUN python -m pip install --no-cache-dir -r requirements-lock.txt

COPY src/ ./src/
COPY data/ /data/
COPY models/best_dqn_model.zip ./models/best_dqn_model.zip
COPY README.md ./

RUN useradd --uid 10001 --no-create-home runner && install -d -m 0777 /out
USER runner

CMD ["python", "-m", "src.training.evaluate_agent", "--submission"]
