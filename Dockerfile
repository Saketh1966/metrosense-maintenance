FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY source ./source
COPY scripts ./scripts
COPY config ./config
COPY frontend ./frontend
COPY .env.example .env

EXPOSE 8000

CMD ["uvicorn", "source.metrosense.api:app", "--host", "0.0.0.0", "--port", "8000"]
