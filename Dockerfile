FROM python:3.12-slim-bookworm

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

RUN python -m pip install --no-cache-dir gymnasium==1.2.2 numpy==2.3.5 \
    && python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.9.1+cpu

COPY src/ ./src/
COPY data/ ./data/
COPY models/best_dqn_model.zip ./models/best_dqn_model.zip

CMD ["python", "-m", "src.training.evaluate_agent", "--demo"]
