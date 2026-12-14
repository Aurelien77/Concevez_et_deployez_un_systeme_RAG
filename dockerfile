FROM python:3.11-slim

WORKDIR /app

# Dépendances système
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copier les requirements et installer
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copier le code
COPY backend/ ./backend/
COPY frontend/ ./frontend/

# Copier l'index FAISS
COPY vector_db/ /app/vector_db/

# Port
EXPOSE 8000

# Lancer l'API
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]