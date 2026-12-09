# Single-container deployment: one backend worker (SQLite needs a single writer process), dashboard served at port 8000.
# Build from the project folder:  docker build -f deploy/Dockerfile -t llm-drift-monitor .
# Run:                            docker run -p 8000:8000 -e ADMIN_TOKEN=change-me -e ALLOWED_HOSTS=your.host llm-drift-monitor
# Mount a volume on /app/data to keep monitoring runs and simulations between container restarts.
FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY backend backend
COPY frontend/dist frontend/dist
RUN useradd -m app && mkdir -p /app/data && chown -R app /app/data
USER app
WORKDIR /app/backend
RUN python -m app.cli setup
EXPOSE 8000
CMD ["sh", "-c", "python -m app.cli serve --host 0.0.0.0 --port ${PORT:-8000}"]
