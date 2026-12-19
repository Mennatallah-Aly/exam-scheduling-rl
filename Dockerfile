FROM python:3.12-slim-bookworm
LABEL org.opencontainers.image.source="https://github.com/Mennatallah-Aly/exam-scheduling-rl"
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

RUN useradd --uid 10001 --no-create-home runner && grep -q '^runner:x:10001:10001:' /etc/passwd && test -s /etc/passwd && test -s /etc/group && install -d -m 0777 /out
USER 10001:10001

CMD ["python", "-m", "src.training.evaluate_agent", "--submission"]
