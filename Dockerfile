# =============================================================================
# One image for both:
#   - development : JupyterLab for the EDA notebook   (docker compose up eda)
#   - deployment  : runs the ML pipeline via run.sh  (docker compose run --rm pipeline)
# =============================================================================
FROM python:3.12-slim

# Don't write .pyc files; print logs immediately
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install dependencies first so this layer is cached when only code changes
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Copy the project (files listed in .dockerignore are skipped)
COPY . .

# Convert Windows line endings in run.sh, then make it executable
RUN sed -i 's/\r$//' run.sh && chmod +x run.sh

EXPOSE 8888

# Default action: run the ML pipeline
CMD ["bash", "run.sh"]
