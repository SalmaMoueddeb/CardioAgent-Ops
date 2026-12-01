#!/bin/sh
set -e

# Lancement du serveur Ollama en arrière-plan
/bin/ollama serve &
PID=$!

echo "[llm-server] En attente du démarrage du daemon Ollama..."
until curl -s http://localhost:11434/api/tags > /dev/null 2>&1; do
  sleep 1
done
echo "[llm-server] Daemon Ollama actif."

# Vérification de la présence du modèle
if ollama list | grep -q "cardio-agent"; then
  echo "[llm-server] Le modèle cardio-agent est déjà présent."
else
  echo "[llm-server] Initialisation du modèle cardio-agent..."
  if [ -f /app/cardio_model_q4_k_m.gguf ]; then
    echo "[llm-server] Chargement du fichier GGUF local quantifié..."
    ollama create cardio-agent -f /app/Modelfile
  else
    echo "[llm-server] Téléchargement du modèle de base qwen2.5:1.5b..."
    ollama pull qwen2.5:1.5b
    ollama create cardio-agent -f /app/Modelfile
  fi
fi

echo "[llm-server] Modèle cardio-agent prêt et opérationnel sur le port 11434."
wait $PID
