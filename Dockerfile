# One image for all three services (model API, pipeline + dashboard, webhook
# receiver). docker-compose picks which one to run with a different command.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pdm ./pdm
COPY tests ./tests

# Train at build time so the image already contains a model. Training in the
# build and serving in the same image guarantees the scikit-learn versions match.
RUN python -m pdm.train

RUN useradd --create-home appuser
USER appuser

EXPOSE 5000 5001 5002

# default: the dashboard + pipeline (overridden per service in docker-compose.yml)
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "1", "--threads", "4", "pdm.dashboard:get_app()"]
