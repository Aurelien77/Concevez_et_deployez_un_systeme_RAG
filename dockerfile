FROM python:3.11-slim

WORKDIR /app

# Dépendances système minimales
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copier les requirements
COPY requirements.txt .

# Installer PyTorch en version CPU uniquement (évite les libs NVIDIA)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Installer le reste des dépendances
RUN pip install --no-cache-dir -r requirements.txt

# Copier le code et l'index
COPY backend/ ./backend/
COPY frontend/ ./frontend/
COPY vector_db/ /app/vector_db/

# Cppier les tests 
COPY tests/ ./tests/

EXPOSE 8000

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]