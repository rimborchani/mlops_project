
# Image Python de base
FROM python:3.11-slim

# Définir le répertoire de travail
WORKDIR /app

# Éviter les fichiers .pyc et activer les logs
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Copier le fichier des dépendances
COPY requirements-docker.txt .

# Installer les dépendances
RUN pip install --no-cache-dir -r requirements-docker.txt

# Copier les fichiers nécessaires
COPY app.py .
COPY weather_decision_tree.joblib .

# Exposer le port FastAPI
EXPOSE 8000

# Lancer l'application FastAPI
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
