FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY data/ data/
COPY src/ src/
COPY tests/ tests/
COPY pytest.ini .
COPY metrics.json .

CMD ["python", "-m", "shopper_intent.cli", "--data", "data/online_shoppers_intention.csv", "--out", "metrics.json"]
