# Amazon Customer Behavior Analysis – ML + Dockerized API

This project analyzes Amazon customer behavior survey data to:
- Predict **shopping satisfaction** using a RandomForest model.
- Perform **customer clustering** (KMeans) to identify segments.
- Generate simple **marketing recommendations** per customer.
- Expose the analysis as a **Flask REST API**, containerized with **Docker**.

## 1. Project Structure

- `behavior_api.py` – Loads the survey CSV, parses features, trains:
  - RandomForest classifier for `Shopping_Satisfaction`
  - KMeans clustering for segments
  - Flask API with:
    - `POST /predict_satisfaction`
    - `GET /cluster_summary`
    - `POST /customer_recommendation`
- `Dockerfile` – Containerizes the Flask API.
- `requirements.txt` – Python dependencies.
- `Amazon-Customer-Behavior-Survey.csv` – Survey dataset (cleaned).

## 2. How to run locally (without Docker)

```bash
pip install -r requirements.txt
python behavior_api.py
