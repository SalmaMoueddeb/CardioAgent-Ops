"""
mlflow_setup.py — cree (ou met a jour) les experiences MLflow du projet,
avec une description et des tags visibles dans l'interface.

Optionnel : svm_classification.py cree lui-meme l'experience si elle
n'existe pas. Ce script sert a la creer proprement AVANT, avec sa
description, et a en ajouter d'autres (une par famille de runs).

Usage :
    python3 mlflow_setup.py
Variable d'environnement : MLFLOW_TRACKING_URI (defaut http://localhost:5000)
"""
import os

import mlflow
from mlflow.tracking import MlflowClient

MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")


EXPERIMENTS = {
    "audio-engine-benchmark": {
        "description": (
            "Comparaison des algorithmes de classification PCG (normal / abnormal) "
            "sur ourdataset : SVM linear et RBF, puis les autres modeles. "
            "Critere de selection : recall moyen sur la classe abnormal."
        ),
        "tags": {"service": "audio-engine", "type": "benchmark", "dataset": "ourdataset"},
    },
    "audio-engine-inference": {
        "description": "Suivi des predictions du service audio-engine en production.",
        "tags": {"service": "audio-engine", "type": "inference"},
    },
}


def main() -> None:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient()

    for name, cfg in EXPERIMENTS.items():
        exp = client.get_experiment_by_name(name)
        if exp is None:
            exp_id = client.create_experiment(name)   # artefacts : geres par le serveur (--serve-artifacts)
            print(f"[cree]        {name} (id={exp_id})")
        else:
            exp_id = exp.experiment_id
            if exp.lifecycle_stage == "deleted":
                client.restore_experiment(exp_id)
                print(f"[restaure]    {name} (id={exp_id})")
            else:
                print(f"[existe deja] {name} (id={exp_id})")

        # "mlflow.note.content" = champ Description affiche dans l'interface
        client.set_experiment_tag(exp_id, "mlflow.note.content", cfg["description"])
        for key, value in cfg["tags"].items():
            client.set_experiment_tag(exp_id, key, value)

    print(f"\nExperiences visibles sur {MLFLOW_TRACKING_URI}")


if __name__ == "__main__":
    main()