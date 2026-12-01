"""Script d'export du modèle LoRA fine-tuné vers le format GGUF (q4_k_m) pour Ollama.

Étapes :
1. Fusion des poids LoRA avec le modèle de base (merge_and_unload).
2. Sauvegarde du modèle complet fusionné en float16.
3. Quantification et export GGUF (q4_k_m) via Unsloth ou llama.cpp.
4. Copie de l'artefact GGUF vers llm-server/ pour exécution Ollama.

Usage :
    python export_gguf.py --adapter-dir outputs/cardio-lora --output-dir ../llm-server
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_ADAPTER_DIR = HERE / "outputs" / "cardio-lora"
DEFAULT_LLM_SERVER_DIR = HERE.parent / "llm-server"
GGUF_FILENAME = "cardio_model_q4_k_m.gguf"


def export_with_unsloth(adapter_dir: Path, output_file: Path) -> bool:
    """Tente l'export direct en GGUF 4-bit via Unsloth."""
    try:
        from unsloth import FastLanguageModel

        print("✓ Tentative d'export GGUF avec Unsloth...")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(adapter_dir),
            max_seq_length=1024,
            load_in_4bit=True,
        )
        # Unsloth intègre la conversion GGUF q4_k_m nativement
        model.save_pretrained_gguf(
            str(output_file.parent / "gguf_export"),
            tokenizer,
            quantization_method="q4_k_m",
        )
        exported = output_file.parent / "gguf_export" / f"{output_file.name}"
        if exported.exists():
            shutil.copy2(exported, output_file)
            print(f"✓ GGUF exporté avec succès : {output_file}")
            return True
    except Exception as exc:
        print(f"ℹ Unsloth direct GGUF non disponible ({exc}).")
    return False


def export_merge_hf(adapter_dir: Path, merged_dir: Path) -> Path:
    """Fusionne l'adaptateur LoRA avec le modèle de base via Hugging Face PEFT."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import json

    adapter_config_path = adapter_dir / "adapter_config.json"
    if not adapter_config_path.exists():
        raise FileNotFoundError(f"Config LoRA introuvable : {adapter_config_path}")

    with adapter_config_path.open() as f:
        config = json.load(f)
    base_model_name = config.get("base_model_name_or_path", "Qwen/Qwen2.5-1.5B-Instruct")

    print(f"Chargement du modèle de base : {base_model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        device_map="cpu",
        torch_dtype="auto",
        trust_remote_code=True,
    )

    print(f"Application de l'adaptateur LoRA depuis {adapter_dir}...")
    model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    print("Fusion des poids LoRA dans le modèle de base (merge_and_unload)...")
    merged_model = model.merge_and_unload()

    merged_dir.mkdir(parents=True, exist_ok=True)
    print(f"Sauvegarde du modèle fusionné dans {merged_dir}...")
    merged_model.save_pretrained(str(merged_dir))
    tokenizer.save_pretrained(str(merged_dir))
    print("✓ Modèle fusionné avec succès.")
    return merged_dir


def update_modelfile(llm_server_dir: Path, gguf_path: Path | None):
    """Met à jour le Modelfile Ollama dans le dossier llm-server."""
    modelfile_path = llm_server_dir / "Modelfile"

    from_line = f"FROM ./{gguf_path.name}" if gguf_path and gguf_path.exists() else "FROM qwen2.5:1.5b"

    content = f"""# Modelfile pour le serveur LLM souverain CardioAgent
{from_line}

# Hyperparamètres d'inférence clinique
PARAMETER temperature 0.2
PARAMETER top_p 0.9
PARAMETER stop "<|im_end|>"
PARAMETER stop "<|endoftext|>"

# Prompt Système Spécialisé Cardiologie
SYSTEM \"\"\"Tu es CardioAgent-LLM, un assistant médical d'intelligence artificielle spécialisé en cardiologie clinique et en analyse phonocardiographique (PCG).
Tu analyses rigoureusement les résultats fournis par les modèles acoustiques (probabilités normales/anormales, type de souffle détecté, S1/S2/S3/S4) et tu formules une synthèse diagnostique argumentée accompagnée des recommandations cardiologiques selon les directives internationales de l'ESC et de l'AHA.
Tes réponses sont structurées, prudentes, objectives et rappellent toujours que cette analyse constitue une aide à la décision et ne se substitue pas à une consultation médicale.\"\"\"
"""
    modelfile_path.write_text(content, encoding="utf-8")
    print(f"✓ Modelfile Ollama mis à jour : {modelfile_path}")


def main():
    parser = argparse.ArgumentParser(description="Export GGUF / Ollama pour CardioAgent.")
    parser.add_argument("--adapter-dir", type=str, default=str(DEFAULT_ADAPTER_DIR), help="Dossier de l'adaptateur LoRA.")
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_LLM_SERVER_DIR), help="Dossier cible llm-server.")
    args = parser.parse_args()

    adapter_path = Path(args.adapter_dir)
    target_dir = Path(args.output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    final_gguf = target_dir / GGUF_FILENAME

    print("=" * 60)
    print("  EXPORT DU MODÈLE CARDIOLOGIQUE VERS OLLAMA / GGUF")
    print("=" * 60)

    if not adapter_path.exists():
        print(f"ℹ L'adaptateur LoRA n'a pas encore été entraîné ({adapter_path}).")
        print("  Création du Modelfile avec le modèle de base pour le déploiement immédiat...")
        update_modelfile(target_dir, None)
        print("  Dès que l'entraînement sera lancé, ré-exécutez ce script pour lier le modèle quantifié.")
        return

    # 1. Tentative Unsloth direct GGUF
    success = export_with_unsloth(adapter_path, final_gguf)

    # 2. Si non disponible, fusion des poids HF
    if not success:
        merged_dir = adapter_path.parent / "merged_model"
        export_merge_hf(adapter_path, merged_dir)
        print(f"\nPour convertir le modèle fusionné en GGUF q4_k_m :")
        print(f"  python -m llama_cpp.convert {merged_dir} --outfile {final_gguf} --outtype q4_k_m")
        print("  Ou utilisez llama.cpp quantize.")

    # 3. Mise à jour du Modelfile
    update_modelfile(target_dir, final_gguf if final_gguf.exists() else None)
    print("\n✓ Export terminé.")


if __name__ == "__main__":
    main()
