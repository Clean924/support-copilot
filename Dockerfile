FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app ./app
COPY data/kb ./data/kb
COPY scripts ./scripts

# Ticket records persist on a volume; the classifier model is mounted or
# trained separately (see README) because artifacts are not committed.
ENV DATABASE_PATH=/data/tickets.db
VOLUME ["/data"]
EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
