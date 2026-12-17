FROM python:3.12-slim-bookworm

WORKDIR /app

# The grading run mounts the root filesystem read-only: only /tmp and /out
# are writable, so every cache a library might create points at /tmp.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    MPLCONFIGDIR=/tmp/mpl \
    XDG_CACHE_HOME=/tmp/cache \
    TORCH_HOME=/tmp/torch

COPY requirements-lock.txt ./

RUN python -m pip install --no-cache-dir -r requirements-lock.txt

COPY src/ ./src/
COPY data/ ./data/
COPY models/best_dqn_model.zip ./models/best_dqn_model.zip
COPY README.md ./

RUN python -c "import torch, gymnasium, pandas" \
 && useradd --create-home --uid 10001 runner

USER runner

# No arguments needed. Uses /data only when it holds the full dataset layout,
# otherwise the dataset baked into /app/data; writes summary.txt and
# dqn_evaluation.csv to /out when it is mounted and writable.
CMD ["python", "-m", "src.training.evaluate_agent", "--demo", "--input-dir", "/data", "--out-dir", "/out"]
