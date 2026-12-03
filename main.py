import subprocess
import sys

import model_pipeline as ml


# 1. Installation des dependances
def install_dependencies():
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-r",
            "requirements.txt",
        ],
        check=True,
    )


# 2. Preparation des donnees
def prepare():
    return ml.prepare_data()


# 3. Entrainement
def train(X_train, y_train):
    return ml.train_model(X_train, y_train)


# 4. Sauvegarde
def save(model):
    ml.save_model(model)

    ml.save_tree_image(
        model,
        ml.feature_names,
        ml.label_encoder,
    )

    ml.plot_feature_importances(
        model,
        ml.feature_names,
    )


# 5. Chargement
def load():
    return ml.load_model()


# 6. Evaluation
def evaluate(model, X_test, y_test):
    return ml.evaluate_model(model, X_test, y_test)


# 7. Prediction
def prediction(model, encoder, precipitation, temp_max, temp_min, wind):
    return ml.predict_weather(
        model,
        encoder,
        precipitation,
        temp_max,
        temp_min,
        wind,
    )
