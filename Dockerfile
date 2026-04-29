# Stage 1: build React
FROM node:20-slim AS frontend
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: Python runtime
FROM python:3.11-slim
WORKDIR /app

# CPU-only PyTorch (~170 MB vs ~800 MB GPU)
RUN pip install --no-cache-dir \
    torch==2.3.0+cpu torchvision==0.18.0+cpu \
    --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/ ./backend/
COPY pipeline/ ./pipeline/
COPY models/ ./models/
COPY --from=frontend /app/frontend/dist ./frontend/dist

RUN mkdir -p data/clean data/unclean results

EXPOSE 7860
ENV PYTHONUNBUFFERED=1

CMD ["gunicorn", "backend.app:create_app()", \
     "--bind", "0.0.0.0:7860", \
     "--timeout", "120", \
     "--workers", "1"]
