
import argparse
import subprocess
import sys
from pathlib import Path

from prefect import flow, task

# Réutilisation des fonctions définies dans main.py
from main import (
    install_dependencies,
    prepare,
    train,
    save,
    load,
    evaluate,
)


# ==========================================
# 1. INSTALLATION DES DEPENDANCES
# ==========================================

@task(name="Installer les dépendances")
def install_dependencies_task():

    install_dependencies()

    print("Dépendances installées avec succès !")


# ==========================================
# 2. PREPARATION DES DONNEES
# ==========================================

@task(name="Préparation des données")
def prepare_data_task():

    data = prepare()

    print("Préparation des données terminée !")

    return data


# ==========================================
# 3. ENTRAINEMENT DU MODELE AVEC MLFLOW
# ==========================================

@task(name="Entraînement du modèle avec MLflow")
def train_model_task(data):

    X_train, X_test, y_train, y_test = data

    print("Début de l'entraînement du modèle...")

    # Transmission des données train et test
    # MLflow enregistrera les paramètres et métriques
    model = train(
        X_train,
        y_train,
        X_test,
        y_test
    )

    print("Entraînement terminé avec succès !")
    print("Expérience enregistrée dans MLflow.")

    return model


# ==========================================
# 4. SAUVEGARDE DU MODELE
# ==========================================

@task(name="Sauvegarder le modèle")
def save_model_task(model):

    save(model)

    print("Modèle sauvegardé avec succès !")


# ==========================================
# 5. CHARGEMENT DU MODELE
# ==========================================

@task(name="Charger le modèle")
def load_model_task():

    artifact = load()

    print("Modèle chargé avec succès !")

    return artifact


# ==========================================
# 6. EVALUATION DU MODELE
# ==========================================

@task(name="Évaluer le modèle")
def evaluate_model_task(model, data):

    X_train, X_test, y_train, y_test = data

    results = evaluate(
        model,
        X_test,
        y_test
    )

    print("Évaluation terminée !")
    print("Résultats :", results)

    return results


# ==========================================
# FLOW 1 : EXECUTION DE TOUTES LES ETAPES
# ==========================================

@flow(name="all")
def all_flow():

    # Installation
    install_dependencies_task()

    # Préparation
    data = prepare_data_task()

    # Entraînement avec MLflow
    model = train_model_task(data)

    # Sauvegarde
    save_model_task(model)

    # Chargement
    artifact = load_model_task()

    loaded_model, encoder, features = artifact

    # Evaluation
    results = evaluate_model_task(
        loaded_model,
        data
    )

    return results


# ==========================================
# FLOW 2 : PREPARATION ET ENTRAINEMENT
# ==========================================

@flow(name="train")
def train_flow():

    # Préparation des données
    data = prepare_data_task()

    # Entraînement avec MLflow
    model = train_model_task(data)

    # Sauvegarde du modèle
    save_model_task(model)

    return model


# ==========================================
# FLOW 3 : CHARGEMENT ET EVALUATION
# ==========================================

@flow(name="evaluate")
def evaluate_flow():

    # Préparation des données
    data = prepare_data_task()

    # Chargement du modèle
    artifact = load_model_task()

    model, encoder, features = artifact

    # Evaluation
    results = evaluate_model_task(
        model,
        data
    )

    return results


# ==========================================
# 7. LANCEMENT DE FASTAPI
# ==========================================

@task(name="Lancer l'API FastAPI")
def start_api_task():

    print("Démarrage de FastAPI...")

    project_dir = Path(__file__).resolve().parent

    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app:app",
            "--host", "0.0.0.0",
            "--port", "8000",
            "--reload"
        ],
        cwd=str(project_dir)
    )

    print("API FastAPI lancée avec succès !")
    print("PID :", process.pid)
    print("Documentation : http://127.0.0.1:8000/docs")

    return process.pid


# ==========================================
# FLOW 4 : LANCEMENT DE L'API FASTAPI
# ==========================================

@flow(name="api")
def api_flow():

    process_id = start_api_task()

    print(
        f"Serveur FastAPI démarré avec PID : {process_id}"
    )

    return process_id


# ==========================================
# 8. LANCEMENT DEPUIS LE TERMINAL
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Pipeline Machine Learning avec Prefect et MLflow"
    )

    parser.add_argument(
        "--flow",
        choices=["all", "train", "evaluate", "api"],
        required=True,
        help="Flow à exécuter"
    )

    args = parser.parse_args()

    if args.flow == "all":

        all_flow()

    elif args.flow == "train":

        train_flow()

    elif args.flow == "evaluate":

        evaluate_flow()

    elif args.flow == "api":

        api_flow()
