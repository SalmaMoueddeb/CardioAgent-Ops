FROM python:3.12-slim

RUN pip install --no-cache-dir mlflow==2.22.5 "sqlalchemy<2.1"

WORKDIR /mlflow
EXPOSE 5000

CMD ["mlflow", "server", \
     "--host", "0.0.0.0", \
     "--port", "5000", \
     "--backend-store-uri", "sqlite:////mlflow-data/mlflow.db", \
     "--artifacts-destination", "/mlflow-data/artifacts", \
     "--serve-artifacts", \
     "--gunicorn-opts", "--timeout 600"]