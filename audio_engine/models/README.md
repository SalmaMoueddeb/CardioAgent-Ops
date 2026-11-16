# Organisation des modèles

Chaque modèle possède son propre dossier contenant `model.pkl` et
`metadata.json`. Le fichier de métadonnées décrit les classes et les
paramètres de prétraitement utilisés à l'entraînement. Il ne faut jamais
remplacer un modèle sans régénérer ces deux fichiers ensemble.

Le fichier `cache/mel_features.pkl` est uniquement un cache local de features
pour accélérer le réentraînement du SVM. Il ne doit pas être chargé par le
service d'inférence ni copié dans l'image Docker.

Pour entraîner l'arbre de décision :

```bash
cd audio_engine
python decision_tree.py
```

Pour réentraîner le SVM :

```bash
cd audio_engine
python svm_classification.py
```

La validation de l'arbre sépare les patients, et non seulement les fichiers
audio, afin d'éviter qu'un même patient apparaisse dans l'entraînement et le
test.
