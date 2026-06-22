FROM python:3.12-slim

WORKDIR /app

# Install system dependencies if any are needed (e.g. gcc for some python libraries if they compile)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source code
COPY . .

# Expose port 8005
EXPOSE 8005

# Start application
CMD ["uvicorn", "rag_pipeline:app", "--host", "0.0.0.0", "--port", "8005"]
