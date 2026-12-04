
import subprocess
import sys
from pathlib import Path

import model_pipeline as ml


# ==========================================
# 1. INSTALLATION DES DEPENDANCES
# ==========================================

def install_dependencies():

    requirements_file = Path(__file__).resolve().parent / "requirements.txt"

    if not requirements_file.exists():
        raise FileNotFoundError(
            "Le fichier requirements.txt est introuvable."
        )

    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-r",
            str(requirements_file),
        ],
        check=True,
    )

    print("Dépendances installées avec succès !")


# ==========================================
# 2. PREPARATION DES DONNEES
# ==========================================

def prepare():

    print("\n===== PREPARATION DES DONNEES =====")

    X_train, X_test, y_train, y_test = ml.prepare_data()

    return X_train, X_test, y_train, y_test


# ==========================================
# 3. ENTRAINEMENT AVEC MLFLOW
# ==========================================

def train(X_train, y_train):

    print("\n===== ENTRAINEMENT DU MODELE =====")

    model = ml.train_model(
        X_train,
        y_train
    )

    return model


# ==========================================
# 4. EVALUATION
# ==========================================

def evaluate(model, X_test, y_test):

    print("\n===== EVALUATION DU MODELE =====")

    accuracy, y_pred = ml.evaluate_model(
        model,
        X_test,
        y_test
    )

    return accuracy, y_pred


# ==========================================
# 5. GENERATION DES GRAPHIQUES
# ==========================================

def generate_graphs(model):

    print("\n===== GENERATION DES GRAPHIQUES =====")

    # Importance des variables
    ml.plot_feature_importances(
        model,
        ml.feature_names
    )

    # Visualisation de l'arbre
    ml.save_tree_image(
        model,
        ml.feature_names,
        ml.label_encoder
    )

    print("Graphiques générés avec succès !")


# ==========================================
# 6. SAUVEGARDE DU MODELE
# ==========================================

def save(model):

    print("\n===== SAUVEGARDE DU MODELE =====")

    ml.save_model(model)

    print("Modèle sauvegardé avec succès !")


# ==========================================
# 7. CHARGEMENT DU MODELE
# ==========================================

def load():

    print("\n===== CHARGEMENT DU MODELE =====")

    model, encoder, features = ml.load_model()

    return model, encoder, features


# ==========================================
# 8. PREDICTION
# ==========================================

def prediction(
    model,
    encoder,
    precipitation,
    temp_max,
    temp_min,
    wind
):

    return ml.predict_weather(
        model,
        encoder,
        precipitation,
        temp_max,
        temp_min,
        wind
    )


# ==========================================
# 9. EXECUTION PRINCIPALE
# ==========================================

def main():

    try:

        # 1. Préparation des données
        X_train, X_test, y_train, y_test = prepare()

        # 2. Entraînement
        model = train(X_train, y_train)

        # 3. Évaluation
        accuracy, y_pred = evaluate(
            model,
            X_test,
            y_test
        )

        # 4. Génération des graphiques
        generate_graphs(model)

        # 5. Sauvegarde
        save(model)

        print("\n================================")
        print("PIPELINE TERMINE AVEC SUCCES")
        print("================================")
        print(f"Accuracy finale : {accuracy:.4f}")

    except Exception as error:

        print("\nERREUR DANS LE PIPELINE :")
        print(error)

        raise


# ==========================================
# 10. POINT D'ENTREE
# ==========================================

if __name__ == "__main__":

    main()
