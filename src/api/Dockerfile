FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1

COPY requirements-api.txt /app/requirements-api.txt

RUN pip install --no-cache-dir \
    -r /app/requirements-api.txt

COPY src/api/prediction_api.py /app/prediction_api.py
COPY src/ml/data/preprocessing.py /app/preprocessing.py

EXPOSE 8001

CMD ["uvicorn", "prediction_api:app", "--host", "0.0.0.0", "--port", "8001"]
