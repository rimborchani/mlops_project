
"""
Projet : Classification météorologique de Seattle
Algorithme : DecisionTreeClassifier
Suivi des expériences : MLflow
"""

import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import matplotlib

# Sauvegarde des graphiques sans interface graphique (WSL)
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "seattle-weather.xls"
MODEL_FILE = BASE_DIR / "weather_decision_tree.joblib"

TREE_IMAGE = BASE_DIR / "tree_optimal_model.png"
MATRIX_IMAGE = BASE_DIR / "confusion_matrix.png"
IMPORTANCE_IMAGE = BASE_DIR / "feature_importance.png"

TARGET_COLUMN = "weather"

FEATURE_COLUMNS = [
    "precipitation",
    "temp_max",
    "temp_min",
    "wind"
]

RANDOM_STATE = 42
TEST_SIZE = 0.30

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    f"sqlite:///{BASE_DIR / 'mlflow.db'}"
)

MLFLOW_EXPERIMENT_NAME = "seattle-weather-decision-tree"

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

label_encoder = None
feature_names = None
mlflow_run_id = None


# ==========================================
# 2. FONCTION D'ENREGISTREMENT DES ARTEFACTS
# ==========================================

def log_artifact_file(file_path, artifact_path=None):

    file_path = Path(file_path)

    if not file_path.exists():
        print(f"Artefact introuvable : {file_path}")
        return

    if mlflow_run_id is None:
        print("Aucun Run MLflow disponible.")
        return

    with mlflow.start_run(run_id=mlflow_run_id):

        mlflow.log_artifact(
            str(file_path),
            artifact_path=artifact_path
        )

    print(f"Artefact enregistré : {file_path.name}")


# ==========================================
# 3. CHARGEMENT DES DONNEES
# ==========================================

def load_data(file_path=DATA_FILE):

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset introuvable : {file_path}"
        )

    print("Chargement du dataset...")

    # Le fichier fourni est un CSV avec extension .xls
    df = pd.read_csv(file_path)

    df.columns = df.columns.str.strip()

    print("Dataset chargé avec succès.")
    print("Dimensions :", df.shape)
    print("Colonnes :", list(df.columns))

    return df


# ==========================================
# 4. PREPARATION DES DONNEES
# ==========================================

def prepare_data(file_path=DATA_FILE):

    global label_encoder, feature_names

    df = load_data(file_path)

    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Colonnes manquantes : {missing_columns}"
        )

    df = df.dropna(subset=required_columns).copy()

    if "date" in df.columns:
        df.drop(columns=["date"], inplace=True)

    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df = df.dropna(subset=FEATURE_COLUMNS)

    label_encoder = LabelEncoder()

    df["weather_encode"] = label_encoder.fit_transform(
        df[TARGET_COLUMN].astype(str).str.strip()
    )

    X = df[FEATURE_COLUMNS]
    y = df["weather_encode"]

    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("\nPréparation terminée.")
    print("Nombre de lignes :", len(df))
    print("X_train :", X_train.shape)
    print("X_test :", X_test.shape)
    print("Classes météo :", list(label_encoder.classes_))

    return X_train, X_test, y_train, y_test


# ==========================================
# 5. ENTRAINEMENT DU MODELE
# ==========================================

def train_model(X_train, y_train, X_test=None, y_test=None):

    global mlflow_run_id

    print("\nDébut de l'entraînement du modèle...")

    param_grid = {
        "max_depth": range(1, 10)
    }

    decision_tree = DecisionTreeClassifier(
        criterion="gini",
        random_state=RANDOM_STATE
    )

    grid_search = GridSearchCV(
        estimator=decision_tree,
        param_grid=param_grid,
        cv=5,
        scoring="accuracy",
        n_jobs=-1
    )

    with mlflow.start_run(
        run_name="decision_tree_train"
    ) as run:

        mlflow_run_id = run.info.run_id

        # Entraînement
        grid_search.fit(X_train, y_train)

        best_model = grid_search.best_estimator_

        # Enregistrer les paramètres
        mlflow.log_param(
            "algorithm",
            "DecisionTreeClassifier"
        )

        mlflow.log_param("criterion", "gini")
        mlflow.log_param("cv", 5)
        mlflow.log_param("scoring", "accuracy")
        mlflow.log_param("random_state", RANDOM_STATE)

        mlflow.log_param("test_size", TEST_SIZE)

        # Meilleurs hyperparamètres
        mlflow.log_params(
            grid_search.best_params_
        )

        # Métrique de validation croisée
        mlflow.log_metric(
            "cv_accuracy",
            float(grid_search.best_score_)
        )

        print(
            "\nCross Validation Accuracy :",
            grid_search.best_score_
        )

        # Enregistrer le modèle dans MLflow
        mlflow.sklearn.log_model(
            best_model,
            name="decision_tree_model",
            skops_trusted_types=[
                "sklearn.tree._tree.Tree"
            ]
        )

        print("\nMeilleurs paramètres :")
        print(grid_search.best_params_)

        print("Modèle enregistré dans MLflow !")

    return best_model


# ==========================================
# 6. EVALUATION DU MODELE
# ==========================================

def evaluate_model(model, X_test, y_test):

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    report = classification_report(
        y_test,
        y_pred,
        labels=range(len(label_encoder.classes_)),
        target_names=label_encoder.classes_,
        zero_division=0,
        output_dict=True
    )

    print("\n===== RESULTATS =====")

    print(f"Accuracy : {accuracy:.4f}")
    print(
        f"Accuracy en pourcentage : {accuracy * 100:.2f}%"
    )

    print("\nRapport de classification :")

    print(
        classification_report(
            y_test,
            y_pred,
            labels=range(len(label_encoder.classes_)),
            target_names=label_encoder.classes_,
            zero_division=0
        )
    )

    # Enregistrer les métriques dans MLflow
    if mlflow_run_id is not None:

        with mlflow.start_run(run_id=mlflow_run_id):

            mlflow.log_metric(
                "test_accuracy",
                float(accuracy)
            )

            mlflow.log_metric(
                "test_macro_f1",
                float(report["macro avg"]["f1-score"])
            )

            mlflow.log_metric(
                "test_weighted_f1",
                float(report["weighted avg"]["f1-score"])
            )

    # Matrice de confusion
    matrix = confusion_matrix(
        y_test,
        y_pred,
        labels=range(len(label_encoder.classes_))
    )

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=label_encoder.classes_,
        yticklabels=label_encoder.classes_
    )

    plt.xlabel("Prédictions")
    plt.ylabel("Valeurs réelles")
    plt.title("Matrice de confusion")

    plt.tight_layout()
    plt.savefig(MATRIX_IMAGE, dpi=200)
    plt.close()

    print("Matrice sauvegardée :", MATRIX_IMAGE)

    # Enregistrer le graphique dans MLflow
    log_artifact_file(
        MATRIX_IMAGE,
        artifact_path="evaluation"
    )

    return accuracy, y_pred


# ==========================================
# 7. IMPORTANCE DES VARIABLES
# ==========================================

def plot_feature_importances(model, features):

    importances = pd.Series(
        model.feature_importances_,
        index=features
    ).sort_values(ascending=True)

    print("\nImportance des variables :")
    print(importances.sort_values(ascending=False))

    plt.figure(figsize=(8, 5))

    importances.plot(kind="barh")

    plt.title("Importance des variables")
    plt.xlabel("Importance")
    plt.ylabel("Variables")

    plt.tight_layout()
    plt.savefig(IMPORTANCE_IMAGE, dpi=200)
    plt.close()

    print(
        "Graphique sauvegardé :",
        IMPORTANCE_IMAGE
    )

    log_artifact_file(
        IMPORTANCE_IMAGE,
        artifact_path="evaluation"
    )


# ==========================================
# 8. VISUALISATION DE L'ARBRE
# ==========================================

def save_tree_image(model, features, encoder):

    plt.figure(figsize=(24, 12))

    plot_tree(
        model,
        filled=True,
        rounded=True,
        feature_names=features,
        class_names=[
            str(c) for c in encoder.classes_
        ],
        fontsize=9
    )

    plt.title("Arbre de décision optimisé")

    plt.tight_layout()

    plt.savefig(
        TREE_IMAGE,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    print("Arbre sauvegardé :", TREE_IMAGE)

    log_artifact_file(
        TREE_IMAGE,
        artifact_path="evaluation"
    )


# ==========================================
# 9. SAUVEGARDE DU MODELE
# ==========================================

def save_model(model):

    joblib.dump(
        {
            "model": model,
            "label_encoder": label_encoder,
            "feature_names": feature_names,
            "mlflow_run_id": mlflow_run_id
        },
        MODEL_FILE
    )

    print("\nModèle sauvegardé :", MODEL_FILE)

    # Enregistrer le fichier JOBLIB dans MLflow
    log_artifact_file(
        MODEL_FILE,
        artifact_path="models"
    )


# ==========================================
# 10. CHARGEMENT DU MODELE
# ==========================================

def load_model():

    global mlflow_run_id

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Modèle introuvable : {MODEL_FILE}"
        )

    saved_objects = joblib.load(MODEL_FILE)

    mlflow_run_id = saved_objects.get(
        "mlflow_run_id",
        mlflow_run_id
    )

    print("Modèle chargé avec succès.")

    return (
        saved_objects["model"],
        saved_objects["label_encoder"],
        saved_objects["feature_names"]
    )


# ==========================================
# 11. PREDICTION
# ==========================================

def predict_weather(
    model,
    encoder,
    precipitation,
    temp_max,
    temp_min,
    wind
):

    observation = pd.DataFrame(
        [[precipitation, temp_max, temp_min, wind]],
        columns=FEATURE_COLUMNS
    )

    prediction = model.predict(observation)

    weather_name = encoder.inverse_transform(
        prediction
    )[0]

    print("\n===== PREDICTION METEO =====")

    print("Précipitation :", precipitation)
    print("Température maximale :", temp_max)
    print("Température minimale :", temp_min)
    print("Vent :", wind)
    print("Météo prédite :", weather_name)

    return weather_name
