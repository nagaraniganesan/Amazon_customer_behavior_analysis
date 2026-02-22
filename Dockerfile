FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy CSV and API script
COPY Amazon-Customer-Behavior-Survey.csv .
COPY behavior_api.py .

EXPOSE 5000

CMD ["python", "behavior_api.py"]
