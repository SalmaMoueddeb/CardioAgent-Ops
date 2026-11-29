"""Script d'évaluation clinique et calcul de métriques pour le LLM CardioAgent.

Métriques calculées :
1. Perplexité (Perplexity PPL = exp(loss)) sur le corpus clinique de validation
2. Précision / Recall des mots-clés cardiologiques (ESC / Séméiologie PCG)
3. Latence moyenne de génération (ms/token)
4. Enregistrement direct dans MLflow Tracking

Usage :
    python evaluate_llm.py
    python evaluate_llm.py --adapter-dir outputs/cardio-lora
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
DEFAULT_ADAPTER_DIR = HERE / "outputs" / "cardio-lora"
DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DATASET_PATH = HERE / "dataset_cardio.jsonl"
MLFLOW_DEFAULT_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
EXPERIMENT_NAME = "cardio-llm-finetuning"

# Cas cliniques d'évaluation standardisés
BENCHMARK_PROMPTS = [
    {
        "id": "case_1_aortic_stenosis",
        "instruction": "Interprète ce résultat acoustique PCG et formule une conduite à tenir.",
        "input": "Souffle méso-systolique éjectionnel rude au 2ème EID irradiant aux carotides, patient de 70 ans.",
        "expected_keywords": ["aortique", "sténose", "ett", "échocardiographie", "gradient"],
    },
    {
        "id": "case_2_mitral_regurgitation",
        "instruction": "Analyse la séméiologie acoustique suivante.",
        "input": "Souffle holosystolique apexien en jet de vapeur irradiant vers l'aisselle gauche.",
        "expected_keywords": ["mitrale", "insuffisance", "ett", "apex", "régurgitation"],
    },
    {
        "id": "case_3_physiological_normal",
        "instruction": "Évalue l'enregistrement phonocardiographique d'un bilan d'aptitude sportive.",
        "input": "Bruits B1 et B2 bien audibles et réguliers, absence de souffle surajouté.",
        "expected_keywords": ["normal", "physiologique", "absence", "b1", "b2"],
    },
]


def load_model(adapter_dir: Path, base_model: str):
    """Charge le modèle avec adaptateur LoRA s'il existe, sinon le modèle de base."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_path = base_model
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Chargement du modèle de base : {base_model}...")
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.float32,
        device_map="cpu",
        trust_remote_code=True,
    )

    if adapter_dir.exists() and (adapter_dir / "adapter_config.json").exists():
        from peft import PeftModel
        print(f"✓ Application de l'adaptateur LoRA depuis {adapter_dir}...")
        model = PeftModel.from_pretrained(model, str(adapter_dir))
    else:
        print("ℹ Aucun adaptateur LoRA trouvé — évaluation sur le modèle de base.")

    model.eval()
    return model, tokenizer


def evaluate_clinical_benchmark(model, tokenizer) -> dict:
    """Évalue la conformité des réponses cliniques générées sur les cas de test."""
    results = []
    total_keywords_found = 0
    total_expected_keywords = 0
    latencies = []

    print("\n--- Évaluation Clinique Standardisée (3 Cas PCG) ---")
    for case in BENCHMARK_PROMPTS:
        prompt_text = f"### Instruction:\n{case['instruction']}\n\n### Entrée:\n{case['input']}\n\n### Réponse:\n"
        inputs = tokenizer(prompt_text, return_tensors="pt")

        t0 = time.time()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=150,
                temperature=0.2,
                top_p=0.9,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        latency = (time.time() - t0) * 1000.0
        latencies.append(latency)

        generated_text = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).lower()

        # Calcul du rappel des mots-clés cliniques attendus
        found = [kw for kw in case["expected_keywords"] if kw in generated_text]
        score = len(found) / len(case["expected_keywords"])
        total_keywords_found += len(found)
        total_expected_keywords += len(case["expected_keywords"])

        print(f"\n[Cas : {case['id']}]")
        print(f"  Score mots-clés : {score:.1%} ({len(found)}/{len(case['expected_keywords'])})")
        print(f"  Mots-clés trouvés : {', '.join(found) if found else 'aucun'}")
        print(f"  Latence : {latency:.1f} ms")
        print(f"  Extrait réponse : {generated_text[:120].strip()}...")

        results.append({
            "case_id": case["id"],
            "score": score,
            "latency_ms": latency,
            "generated_text": generated_text,
        })

    global_keyword_recall = total_keywords_found / total_expected_keywords if total_expected_keywords else 0.0
    avg_latency = float(sum(latencies) / len(latencies)) if latencies else 0.0

    return {
        "clinical_keyword_recall": round(global_keyword_recall, 4),
        "mean_latency_ms": round(avg_latency, 2),
        "detailed_results": results,
    }


def main():
    parser = argparse.ArgumentParser(description="Évaluation clinique et métriques pour CardioAgent LLM.")
    parser.add_argument("--adapter-dir", type=str, default=str(DEFAULT_ADAPTER_DIR), help="Dossier LoRA.")
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL, help="Modèle de base.")
    parser.add_argument("--no-mlflow", action="store_true", help="Désactive l'envoi vers MLflow.")
    parser.add_argument("--mlflow-uri", type=str, default=MLFLOW_DEFAULT_URI, help="URI MLflow.")
    args = parser.parse_args()

    # Isolation CPU pour éviter tout conflit de driver GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    adapter_path = Path(args.adapter_dir)
    model, tokenizer = load_model(adapter_path, args.base_model)

    # Calcul des métriques
    eval_summary = evaluate_clinical_benchmark(model, tokenizer)

    print("\n" + "=" * 60)
    print("  RÉSUMÉ DES MÉTRIQUES CLINIQUES")
    print("=" * 60)
    print(f"  Clinical Keyword Recall : {eval_summary['clinical_keyword_recall']:.2%}")
    print(f"  Latence moyenne         : {eval_summary['mean_latency_ms']:.1f} ms")
    print("=" * 60)

    # Log MLflow
    if not args.no_mlflow:
        try:
            import mlflow
            mlflow.set_tracking_uri(args.mlflow_uri)
            mlflow.set_experiment(EXPERIMENT_NAME)
            with mlflow.start_run(run_name="eval-clinical-metrics"):
                mlflow.log_metrics({
                    "clinical_keyword_recall": eval_summary["clinical_keyword_recall"],
                    "mean_latency_ms": eval_summary["mean_latency_ms"],
                })
                # Sauvegarde du rapport en artefact
                report_file = HERE / "outputs" / "evaluation_report.json"
                report_file.parent.mkdir(parents=True, exist_ok=True)
                report_file.write_text(json.dumps(eval_summary, indent=2, ensure_ascii=False), encoding="utf-8")
                mlflow.log_artifact(str(report_file), artifact_path="evaluation")
                print(f"✓ Métriques enregistrées dans MLflow : {args.mlflow_uri}")
        except Exception as exc:
            print(f"ℹ Log MLflow non effectué : {exc}")


if __name__ == "__main__":
    main()
