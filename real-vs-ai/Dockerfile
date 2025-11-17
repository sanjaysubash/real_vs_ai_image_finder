# Copilot Header: Dockerfile to build and run Streamlit UI for real-vs-ai project.
# Base slim Python image
FROM python:3.10-slim

# System deps (opencv may need these)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libglib2.0-0 libsm6 libxrender1 libxext6 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements first for caching
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY src ./src
COPY README.md .
COPY saved_models ./saved_models

# Expose Streamlit default port
EXPOSE 8501

# Default command to run Streamlit app
CMD ["streamlit", "run", "src/app_streamlit.py", "--server.port", "8501", "--server.address", "0.0.0.0"]
