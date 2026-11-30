"""Script d'entraînement et Fine-Tuning QLoRA (PEFT) pour CardioAgent.

Modèle de base : Qwen/Qwen2.5-1.5B-Instruct (ou Qwen2.5-7B / Llama-3.1-8B)
Quantification : 4-bit (NF4 / bitsandbytes ou Unsloth si CUDA disponible, CPU sinon)
Méthode        : LoRA (r=16, alpha=32, target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj'])
Suivi          : MLflow Tracking (http://localhost:5000), log du train_loss et hyperparamètres

Usage :
    python train_qlora.py --max-steps 10      # Test rapide (10 itérations, visualisable sur MLflow)
    python train_qlora.py --epochs 1          # 1 époque complète
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# ───────────────────────── Détection & Isolation du Device ───────────────────
def check_device(requested: str = "auto") -> str:
    """Vérifie la compatibilité réelle du GPU et force le CPU si le driver est obsolète."""
    if requested == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        return "cpu"
    try:
        import torch
        if torch.cuda.is_available():
            # Test réel d'allocation mémoire pour intercepter un driver NVIDIA trop ancien
            t = torch.zeros(1).cuda()
            del t
            return "cuda"
    except Exception as exc:
        print(f"⚠ GPU inutilisable : {exc}")
        print("  → Mettez à jour votre driver NVIDIA Windows vers ≥ 525 :")
        print("    https://www.nvidia.com/Download/index.aspx")
        print("  → Entraînement basculé sur CPU (plus lent, mais fonctionnel).")

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    return "cpu"


# ───────────────────────── Chemins et Constantes ──────────────────────────────
HERE = Path(__file__).resolve().parent
DATASET_PATH = HERE / "dataset_cardio.jsonl"
DEFAULT_OUTPUT_DIR = HERE / "outputs" / "cardio-lora"
DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
MLFLOW_DEFAULT_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
EXPERIMENT_NAME = "cardio-llm-finetuning"

PROMPT_TEMPLATE = """### Instruction:
{instruction}

### Entrée:
{input}

### Réponse:
{output}"""

PROMPT_NO_INPUT = """### Instruction:
{instruction}

### Réponse:
{output}"""


# ───────────────────────── Chargement du Dataset ──────────────────────────────
def format_alpaca_dataset(dataset_file: Path) -> list[str]:
    """Charge le JSONL et génère les textes d'entraînement formatés."""
    if not dataset_file.exists():
        raise FileNotFoundError(f"Dataset introuvable : {dataset_file}")

    texts = []
    with dataset_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            inp = item.get("input", "").strip()
            if inp:
                text = PROMPT_TEMPLATE.format(
                    instruction=item["instruction"].strip(),
                    input=inp,
                    output=item["output"].strip(),
                )
            else:
                text = PROMPT_NO_INPUT.format(
                    instruction=item["instruction"].strip(),
                    output=item["output"].strip(),
                )
            texts.append(text)
    return texts


# ───────────────────────── Initialisation Modèle (Unsloth / PEFT) ────────────
def load_model_and_tokenizer(model_id: str, lora_r: int, lora_alpha: int, device: str):
    """Charge le modèle et configure l'adaptateur LoRA."""
    import torch

    print(f"Périphérique retenu pour le calcul : {device.upper()}")

    # 1. Tentative Unsloth si CUDA disponible
    if device == "cuda":
        try:
            from unsloth import FastLanguageModel
            print("✓ Utilisation du backend Unsloth (FastLanguageModel)...")
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=model_id,
                max_seq_length=1024,
                load_in_4bit=True,
            )
            model = FastLanguageModel.get_peft_model(
                model,
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=0.05,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                bias="none",
                use_gradient_checkpointing="unsloth",
            )
            return model, tokenizer, "unsloth"
        except (ImportError, Exception) as unsloth_err:
            print(f"ℹ Unsloth indisponible ({unsloth_err}) → Utilisation de HuggingFace PEFT.")

    # 2. Fallback HuggingFace Transformers + PEFT
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if device == "cuda":
        from transformers import BitsAndBytesConfig
        from peft import prepare_model_for_kbit_training

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
        model = prepare_model_for_kbit_training(model)
    else:
        print("✓ Chargement du modèle sur CPU en précision float32.")
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float32,
            trust_remote_code=True,
        )

    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model, tokenizer, "peft"


# ───────────────────────── Entraînement ───────────────────────────────────────
def train(args):
    device = check_device(args.device)

    print("=" * 60)
    print("  CARDIOAGENT — FINE-TUNING QLoRA DU LLM CLINIQUE")
    print("=" * 60)
    print(f"Modèle de base : {args.model}")
    print(f"Dataset        : {args.dataset}")
    print(f"Epochs         : {args.epochs}")
    print(f"Max steps      : {args.max_steps if args.max_steps > 0 else 'Complet (par époque)'}")
    print(f"Batch size     : {args.batch_size} (Grad Accum: {args.grad_accum})")
    print(f"Learning rate  : {args.lr}")
    print(f"LoRA           : r={args.lora_r}, alpha={args.lora_alpha}")
    print(f"Périphérique   : {device.upper()}")
    print(f"Sortie         : {args.output_dir}")

    # 1. Données & Découpage Train / Validation (85% / 15%)
    raw_texts = format_alpaca_dataset(Path(args.dataset))
    print(f"\n[1/4] Dataset chargé : {len(raw_texts)} paires d'instructions.")

    from datasets import Dataset
    full_dataset = Dataset.from_dict({"text": raw_texts})
    split_ds = full_dataset.train_test_split(test_size=0.15, seed=42)
    train_split = split_ds["train"]
    eval_split = split_ds["test"]
    print(f"      Split : {len(train_split)} entraînement, {len(eval_split)} validation.")

    # 2. Modèle et Tokenizer
    print("\n[2/4] Chargement du modèle et configuration LoRA...")
    model, tokenizer, backend = load_model_and_tokenizer(
        model_id=args.model,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        device=device,
    )

    # 3. MLflow Tracking
    mlflow_run = None
    if not args.no_mlflow:
        try:
            import mlflow
            mlflow.set_tracking_uri(args.mlflow_uri)
            mlflow.set_experiment(EXPERIMENT_NAME)
            mlflow_run = mlflow.start_run(run_name=f"qlora-{Path(args.model).name}")
            mlflow.log_params({
                "base_model": args.model,
                "epochs": args.epochs,
                "max_steps": args.max_steps,
                "batch_size": args.batch_size,
                "gradient_accumulation_steps": args.grad_accum,
                "learning_rate": args.lr,
                "lora_r": args.lora_r,
                "lora_alpha": args.lora_alpha,
                "backend": backend,
                "device": device,
                "train_samples": len(train_split),
                "eval_samples": len(eval_split),
            })
            print(f"✓ Run MLflow actif : {mlflow_run.info.run_id}")
            print(f"  Expérience : {EXPERIMENT_NAME} ({args.mlflow_uri})")
        except Exception as exc:
            print(f"⚠ Connexion MLflow impossible ({exc}) — poursuite sans MLflow.")
            mlflow_run = None

    # 4. Tokenisation
    print("\n[3/4] Tokenisation des ensembles d'entraînement et validation...")
    def tokenize_fn(example):
        tokenized = tokenizer(
            example["text"],
            truncation=True,
            max_length=1024,
            padding=False,
        )
        tokenized["labels"] = list(tokenized["input_ids"])
        return tokenized

    tokenized_train = train_split.map(tokenize_fn, remove_columns=["text"])
    tokenized_eval = eval_split.map(tokenize_fn, remove_columns=["text"])

    # 5. Entraînement
    print("\n[4/4] Lancement de l'entraînement...")
    import math
    from transformers import Trainer, TrainingArguments, DataCollatorForSeq2Seq

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps if args.max_steps > 0 else -1,
        logging_steps=1,
        save_strategy="epoch" if args.max_steps <= 0 else "no",
        fp16=(device == "cuda"),
        bf16=False,
        use_cpu=(device == "cpu"),
        no_cuda=(device == "cpu"),
        report_to=["mlflow"] if mlflow_run is not None else [],
    )

    data_collator = DataCollatorForSeq2Seq(
        tokenizer,
        pad_to_multiple_of=8,
        return_tensors="pt",
        padding=True,
    )

    trainer = Trainer(
        model=model,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_eval,
        data_collator=data_collator,
        args=training_args,
    )

    train_result = trainer.train()

    # Calcul des métriques de validation
    print("\n[5/5] Calcul des métriques d'évaluation sur le jeu de validation...")
    eval_metrics = trainer.evaluate()

    train_loss = float(train_result.training_loss)
    eval_loss = float(eval_metrics.get("eval_loss", train_loss))
    train_perplexity = round(math.exp(min(train_loss, 20.0)), 4)
    eval_perplexity = round(math.exp(min(eval_loss, 20.0)), 4)
    train_runtime = round(float(train_result.metrics.get("train_runtime", 0.0)), 2)
    samples_per_sec = round(float(train_result.metrics.get("train_samples_per_second", 0.0)), 2)

    # 6. Sauvegarde des adaptateurs LoRA
    print("\n✓ Sauvegarde de l'adaptateur LoRA final...")
    trainer.model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    # Log MLflow complet
    if mlflow_run is not None:
        import mlflow
        mlflow.log_metrics({
            "train_loss": train_loss,
            "eval_loss": eval_loss,
            "train_perplexity": train_perplexity,
            "eval_perplexity": eval_perplexity,
            "training_time_seconds": train_runtime,
            "samples_per_second": samples_per_sec,
        })

        summary_file = output_dir / "training_summary.json"
        summary_file.write_text(
            json.dumps({
                "model": args.model,
                "train_loss": train_loss,
                "eval_loss": eval_loss,
                "train_perplexity": train_perplexity,
                "eval_perplexity": eval_perplexity,
                "training_time_seconds": train_runtime,
                "samples_per_second": samples_per_sec,
                "epochs": args.epochs,
                "max_steps": args.max_steps,
                "device": device,
            }, indent=2),
            encoding="utf-8",
        )
        mlflow.log_artifact(str(summary_file), artifact_path="model_summary")
        mlflow.end_run()

    print("\n" + "=" * 60)
    print("  ✓ ENTRAÎNEMENT & ÉVALUATION TERMINÉS AVEC SUCCÈS")
    print("=" * 60)
    print(f"  Train Loss          : {train_loss:.4f}")
    print(f"  Eval Loss           : {eval_loss:.4f}")
    print(f"  Train Perplexity    : {train_perplexity:.2f}")
    print(f"  Eval Perplexity     : {eval_perplexity:.2f}")
    print(f"  Temps d'entraînement: {train_runtime:.1f}s ({samples_per_sec} samples/s)")
    print(f"  Adaptateur LoRA     : {output_dir}")
    if mlflow_run is not None:
        print(f"\n📊 Visualisez vos courbes et métriques dans MLflow :")
        print(f"   URL directe : http://localhost:5000/#/experiments/{mlflow_run.info.experiment_id}/runs/{mlflow_run.info.run_id}")
    print("=" * 60)


# ───────────────────────── Point d'Entrée ─────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Fine-tuning QLoRA pour CardioAgent.")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Identifiant HuggingFace du modèle.")
    parser.add_argument("--dataset", type=str, default=str(DATASET_PATH), help="Chemin vers dataset_cardio.jsonl.")
    parser.add_argument("--epochs", type=int, default=1, help="Nombre d'époques.")
    parser.add_argument("--max-steps", type=int, default=15, help="Nombre max d'itérations pour test rapide (0 = époques entières).")
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size par device.")
    parser.add_argument("--grad-accum", type=int, default=2, help="Pas d'accumulation de gradients.")
    parser.add_argument("--lr", type=float, default=2e-4, help="Taux d'apprentissage.")
    parser.add_argument("--lora-r", type=int, default=16, help="Rang LoRA.")
    parser.add_argument("--lora-alpha", type=int, default=32, help="Alpha LoRA.")
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR), help="Répertoire de sortie.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="Périphérique d'entraînement.")
    parser.add_argument("--no-mlflow", action="store_true", help="Désactive le suivi MLflow.")
    parser.add_argument("--mlflow-uri", type=str, default=MLFLOW_DEFAULT_URI, help="URI du serveur MLflow.")
    args = parser.parse_args()

    train(args)


if __name__ == "__main__":
    main()
