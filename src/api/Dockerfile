
FROM python:3.11-slim

WORKDIR /app

# Use the project's shared requirements.txt
COPY requirements.txt /app/requirements.txt

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r /app/requirements.txt

COPY src/api/prediction_api.py /app/prediction_api.py

EXPOSE 8001

CMD ["uvicorn", "prediction_api:app", "--host", "0.0.0.0", "--port", "8001"]
