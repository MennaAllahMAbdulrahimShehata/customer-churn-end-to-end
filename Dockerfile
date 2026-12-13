FROM python:3.12-slim
WORKDIR /app
ENV CHURN_HOME=/app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir .
COPY app.py ./
COPY templates ./templates
# Train while building, so the image starts with a ready model.
RUN python -m churn.pipeline.train_pipeline
RUN useradd --create-home appuser
USER appuser
EXPOSE 8000
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "app:app"]
