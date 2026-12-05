
import argparse
import subprocess
import sys
from pathlib import Path

from prefect import flow, task

# Importer les fonctions de main.py sans les modifier
from main import (
    install_dependencies,
    prepare,
    train,
    save,
    load,
    evaluate,
    generate_graphs,
)


# ==========================================
# CONFIGURATION DOCKER
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent

DOCKER_IMAGE = "rim-borchani-mlops"

DOCKERHUB_USERNAME = "rimborchani"

DOCKERHUB_IMAGE = f"{DOCKERHUB_USERNAME}/{DOCKER_IMAGE}:latest"

CONTAINER_NAME = "weather-api"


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

    model = train(X_train, y_train)

    print("Entraînement terminé avec succès !")

    return model


# ==========================================
# 4. SAUVEGARDE DU MODELE
# ==========================================

@task(name="Sauvegarder le modèle")
def save_model_task(model):

    save(model)

    print("Modèle sauvegardé avec succès !")


# ==========================================
# 5. GENERATION DES GRAPHIQUES
# ==========================================

@task(name="Génération des graphiques")
def generate_graphs_task(model):

    generate_graphs(model)

    print("Graphiques générés avec succès !")


# ==========================================
# 6. CHARGEMENT DU MODELE
# ==========================================

@task(name="Charger le modèle")
def load_model_task():

    artifact = load()

    print("Modèle chargé avec succès !")

    return artifact


# ==========================================
# 7. EVALUATION DU MODELE
# ==========================================

@task(name="Évaluer le modèle")
def evaluate_model_task(model, data):

    X_train, X_test, y_train, y_test = data

    accuracy, y_pred = evaluate(
        model,
        X_test,
        y_test
    )

    print("Évaluation terminée !")
    print("Accuracy :", accuracy)

    return accuracy, y_pred


# ==========================================
# FLOW 1 : EXECUTION COMPLETE
# ==========================================

@flow(name="all")
def all_flow():

    install_dependencies_task()

    data = prepare_data_task()

    model = train_model_task(data)

    generate_graphs_task(model)

    save_model_task(model)

    artifact = load_model_task()

    loaded_model, encoder, features = artifact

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

    data = prepare_data_task()

    model = train_model_task(data)

    generate_graphs_task(model)

    save_model_task(model)

    return model


# ==========================================
# FLOW 3 : CHARGEMENT ET EVALUATION
# ==========================================

@flow(name="evaluate")
def evaluate_flow():

    data = prepare_data_task()

    artifact = load_model_task()

    model, encoder, features = artifact

    results = evaluate_model_task(
        model,
        data
    )

    return results


# ==========================================
# 8. LANCEMENT DE FASTAPI
# ==========================================

@task(name="Lancer l'API FastAPI")
def start_api_task():

    print("Démarrage de FastAPI...")

    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app:app",
            "--host", "0.0.0.0",
            "--port", "8000"
        ],
        cwd=str(PROJECT_DIR)
    )

    print("API FastAPI lancée !")
    print("PID :", process.pid)
    print("Documentation : http://localhost:8000/docs")

    return process.pid


# ==========================================
# FLOW 4 : API FASTAPI
# ==========================================

@flow(name="api")
def api_flow():

    process_id = start_api_task()

    return process_id


# ==========================================
# 9. CONSTRUCTION DE L'IMAGE DOCKER
# ==========================================

@task(name="Construire l'image Docker")
def docker_build_task():

    subprocess.run(
        [
            "docker",
            "build",
            "-t",
            DOCKER_IMAGE,
            "."
        ],
        cwd=str(PROJECT_DIR),
        check=True
    )

    print("Image Docker construite avec succès !")


# ==========================================
# 10. LANCEMENT DU CONTENEUR
# ==========================================

@task(name="Lancer le conteneur Docker")
def docker_run_task():

    subprocess.run(
        ["docker", "rm", "-f", CONTAINER_NAME],
        check=False,
        capture_output=True
    )

    subprocess.run(
        [
            "docker",
            "run",
            "-d",
            "--name",
            CONTAINER_NAME,
            "-p",
            "8000:8000",
            DOCKER_IMAGE
        ],
        check=True
    )

    print("Conteneur lancé avec succès !")


# ==========================================
# 11. PUSH SUR DOCKER HUB
# ==========================================

@task(name="Publier l'image sur Docker Hub")
def docker_push_task():

    subprocess.run(
        [
            "docker",
            "tag",
            DOCKER_IMAGE,
            DOCKERHUB_IMAGE
        ],
        check=True
    )

    subprocess.run(
        [
            "docker",
            "push",
            DOCKERHUB_IMAGE
        ],
        check=True
    )

    print("Image publiée sur Docker Hub !")


# ==========================================
# FLOW 5 : AUTOMATISATION CD
# ==========================================

@flow(name="cd_docker")
def cd_docker_flow():

    print("===== DEBUT DU DEPLOIEMENT =====")

    docker_build_task()

    docker_run_task()

    docker_push_task()

    print("===== DEPLOIEMENT TERMINE =====")


# ==========================================
# 12. EXECUTION DEPUIS LE TERMINAL
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Pipeline ML avec Prefect, MLflow et Docker"
    )

    parser.add_argument(
        "--flow",
        choices=[
            "all",
            "train",
            "evaluate",
            "api",
            "cd_docker"
        ],
        required=True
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

    elif args.flow == "cd_docker":
        cd_docker_flow()
