FROM python:3.12-slim-bookworm

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

COPY requirements-lock.txt ./

RUN python -m pip install --no-cache-dir -r requirements-lock.txt

COPY src/ ./src/
COPY data/ ./data/
COPY models/best_dqn_model.zip ./models/best_dqn_model.zip
COPY README.md ./

CMD ["python", "-m", "src.training.evaluate_agent", "--demo"]
