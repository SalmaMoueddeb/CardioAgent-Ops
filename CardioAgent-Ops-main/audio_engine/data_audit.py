"""
data_audit.py — Audit du dataset CardioAgent (T1).

Produit :
  - reports/t1_data_audit.json  (métriques structurées)
  - reports/t1_data_audit.md    (résumé lisible ≤40 lignes)

Vérifie :
  1. Fichiers par source (physionet-a..f, pascal-a, pascal-b) × classe
  2. Statistiques de durée
  3. Duplicats exacts (hash des échantillons audio décodés)
  4. Chevauchement de groupes (patients) entre folds
  5. Prévalence d'anormaux par fold (cible : écart ≤2 points)

Folds : StratifiedGroupKFold(3, shuffle=True, random_state=1)
         définis dans evaluation.py.
"""

import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import librosa
import numpy as np

# Ajouter le répertoire racine au path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from audio_engine.evaluation import (
    identify_source,
    get_group,
    load_dataset,
    get_folds_with_data,
    DATASET_DIR,
)

REPORTS_DIR = ROOT / "reports"


def _audio_hash(filepath: str) -> str:
    """Hash SHA-256 des échantillons audio bruts (après décodage)."""
    try:
        y, _ = librosa.load(filepath, sr=None, mono=True)
        return hashlib.sha256(y.tobytes()).hexdigest()
    except Exception as e:
        return f"ERROR:{e}"


def _duration(filepath: str) -> float:
    """Durée en secondes du fichier audio."""
    try:
        return librosa.get_duration(path=filepath)
    except Exception:
        return float("nan")


def run_audit():
    t0 = time.time()
    print("Chargement du dataset...")
    filenames, paths, y, groups, folds = get_folds_with_data()
    n = len(filenames)
    print(f"  {n} fichiers chargés.")

    # ── 1. Fichiers par source × classe ─────────────────────────────────
    print("1/5 — Distribution source × classe...")
    source_class = defaultdict(lambda: {"normal": 0, "abnormal": 0})
    sources = [identify_source(f) for f in filenames]
    for src, label in zip(sources, y):
        source_class[src]["normal" if label == 0 else "abnormal"] += 1
    source_class = dict(sorted(source_class.items()))

    # ── 2. Statistiques de durée ────────────────────────────────────────
    print("2/5 — Durées audio (peut être long)...")
    durations = np.array([_duration(p) for p in paths])
    valid = durations[~np.isnan(durations)]
    dur_stats = {
        "count": int(len(valid)),
        "mean_s": round(float(np.mean(valid)), 3),
        "std_s": round(float(np.std(valid)), 3),
        "min_s": round(float(np.min(valid)), 3),
        "max_s": round(float(np.max(valid)), 3),
        "median_s": round(float(np.median(valid)), 3),
        "nan_count": int(np.isnan(durations).sum()),
    }

    # ── 3. Duplicats exacts (hash audio) ────────────────────────────────
    print("3/5 — Hashing audio pour duplicats...")
    hashes = [_audio_hash(p) for p in paths]
    hash_to_files = defaultdict(list)
    for fname, h in zip(filenames, hashes):
        if not h.startswith("ERROR"):
            hash_to_files[h].append(fname)
    duplicates = {h: flist for h, flist in hash_to_files.items() if len(flist) > 1}
    n_dup_groups = len(duplicates)
    n_dup_files = sum(len(v) for v in duplicates.values())

    # Duplicats cross-fold
    file_to_fold = {}
    for fold_idx, (train_idx, test_idx) in enumerate(folds):
        for i in test_idx:
            file_to_fold[filenames[i]] = fold_idx

    cross_fold_dups = []
    for h, flist in duplicates.items():
        fold_set = set()
        for f in flist:
            if f in file_to_fold:
                fold_set.add(file_to_fold[f])
        if len(fold_set) > 1:
            cross_fold_dups.append({"hash": h[:16], "files": flist, "folds": sorted(fold_set)})

    # ── 4. Chevauchement de groupes entre folds ─────────────────────────
    print("4/5 — Chevauchement de groupes entre folds...")
    fold_groups = []
    for fold_idx, (train_idx, test_idx) in enumerate(folds):
        g = set(groups[i] for i in test_idx)
        fold_groups.append(g)

    group_overlaps = []
    for i in range(len(folds)):
        for j in range(i + 1, len(folds)):
            overlap = fold_groups[i] & fold_groups[j]
            if overlap:
                group_overlaps.append({
                    "fold_pair": [i, j],
                    "overlap_count": len(overlap),
                    "examples": sorted(list(overlap))[:5],
                })

    # ── 5. Prévalence d'anormaux par fold ───────────────────────────────
    print("5/5 — Prévalence par fold...")
    overall_prev = float(np.mean(y)) * 100
    fold_prev = []
    for fold_idx, (train_idx, test_idx) in enumerate(folds):
        prev = float(np.mean(y[test_idx])) * 100
        fold_prev.append({
            "fold": fold_idx,
            "n_test": len(test_idx),
            "abnormal_pct": round(prev, 2),
            "delta_vs_overall": round(prev - overall_prev, 2),
        })

    max_delta = max(abs(fp["delta_vs_overall"]) for fp in fold_prev)

    # ── Critères d'acceptation ──────────────────────────────────────────
    accept_no_cross_fold_dups = len(cross_fold_dups) == 0
    accept_no_group_overlaps = len(group_overlaps) == 0
    accept_prevalence = max_delta <= 2.0

    elapsed = round(time.time() - t0, 1)

    # ── Écriture des rapports ───────────────────────────────────────────
    REPORTS_DIR.mkdir(exist_ok=True)

    report_json = {
        "task": "T1 — Data audit and leakage",
        "git_commit": "",  # rempli après commit
        "protocol": (
            "Scan complet du dataset. Hash SHA-256 des échantillons audio "
            "décodés pour détecter les duplicats exacts. "
            "Folds : StratifiedGroupKFold(3, shuffle=True, seed=1). "
            "Groupes : ID patient (PASCAL) ou stem fichier (PhysioNet, pas d'ID patient)."
        ),
        "n": n,
        "seed": 1,
        "env": {
            "device": "cpu",
            "libs": "scikit-learn, librosa, numpy",
        },
        "metrics": {
            "total_files": {"value": n, "ci95": None, "std": None},
            "normal_files": {"value": int((y == 0).sum()), "ci95": None, "std": None},
            "abnormal_files": {"value": int((y == 1).sum()), "ci95": None, "std": None},
            "overall_abnormal_pct": {"value": round(overall_prev, 2), "ci95": None, "std": None},
            "duration_mean_s": {"value": dur_stats["mean_s"], "ci95": None, "std": dur_stats["std_s"]},
            "duplicate_groups": {"value": n_dup_groups, "ci95": None, "std": None},
            "duplicate_files": {"value": n_dup_files, "ci95": None, "std": None},
            "cross_fold_duplicates": {"value": len(cross_fold_dups), "ci95": None, "std": None},
            "group_overlaps_across_folds": {"value": len(group_overlaps), "ci95": None, "std": None},
            "max_fold_prevalence_delta": {"value": round(max_delta, 2), "ci95": None, "std": None},
        },
        "source_x_class": source_class,
        "duration_stats": dur_stats,
        "fold_prevalence": fold_prev,
        "duplicates_detail": {
            "total_groups": n_dup_groups,
            "total_files": n_dup_files,
            "cross_fold": cross_fold_dups[:10],
            "examples": {h[:16]: v for h, v in list(duplicates.items())[:5]},
        },
        "group_overlap_detail": group_overlaps[:10],
        "acceptance": {
            "no_cross_fold_duplicates": accept_no_cross_fold_dups,
            "no_group_overlaps": accept_no_group_overlaps,
            "fold_prevalence_within_2pts": accept_prevalence,
            "all_pass": accept_no_cross_fold_dups and accept_no_group_overlaps and accept_prevalence,
        },
        "elapsed_s": elapsed,
    }

    json_path = REPORTS_DIR / "t1_data_audit.json"
    json_path.write_text(json.dumps(report_json, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"✓ {json_path}")

    # ── Rapport Markdown (≤40 lignes) ───────────────────────────────────
    lines = [
        "# T1 — Audit des données et détection de fuites",
        "",
        f"**Fichiers** : {n} ({int((y==0).sum())} normaux, {int((y==1).sum())} anormaux, "
        f"prévalence {overall_prev:.1f} %)",
        "",
        "## Distribution source × classe",
        "",
        "| Source | Normal | Anormal | Total |",
        "|--------|-------:|--------:|------:|",
    ]
    for src, counts in source_class.items():
        t = counts["normal"] + counts["abnormal"]
        lines.append(f"| {src} | {counts['normal']} | {counts['abnormal']} | {t} |")
    lines += [
        "",
        "## Durées",
        f"Moyenne {dur_stats['mean_s']:.1f}s ± {dur_stats['std_s']:.1f}s, "
        f"min {dur_stats['min_s']:.1f}s, max {dur_stats['max_s']:.1f}s, "
        f"médiane {dur_stats['median_s']:.1f}s",
        "",
        "## Duplicats exacts (hash audio)",
        f"- Groupes de duplicats : **{n_dup_groups}** ({n_dup_files} fichiers)",
        f"- Duplicats cross-fold : **{len(cross_fold_dups)}**",
        "",
        "## Chevauchement de groupes entre folds",
        f"- Paires de folds avec chevauchement : **{len(group_overlaps)}**",
    ]
    if group_overlaps:
        for ov in group_overlaps[:3]:
            lines.append(f"  - Folds {ov['fold_pair']} : {ov['overlap_count']} groupes en commun")
    lines += [
        "",
        "## Prévalence par fold",
        "| Fold | N test | Anormal % | Δ vs global |",
        "|------|-------:|----------:|------------:|",
    ]
    for fp in fold_prev:
        lines.append(f"| {fp['fold']} | {fp['n_test']} | {fp['abnormal_pct']:.1f} % | "
                      f"{fp['delta_vs_overall']:+.1f} |")
    lines += [
        "",
        "## Acceptation",
        f"- Pas de duplicats cross-fold : {'✅' if accept_no_cross_fold_dups else '❌'}",
        f"- Pas de chevauchement de groupes : {'✅' if accept_no_group_overlaps else '❌'}",
        f"- Prévalence par fold ≤2 pts d'écart : {'✅' if accept_prevalence else '❌'}",
        f"- **Résultat global : {'PASS ✅' if report_json['acceptance']['all_pass'] else 'FAIL ❌'}**",
    ]
    # Note sur PhysioNet
    lines += [
        "",
        "> **Note** : PhysioNet n'a pas d'ID patient ; chaque fichier est son propre groupe.",
    ]

    md_path = REPORTS_DIR / "t1_data_audit.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"✓ {md_path}")
    print(f"Durée totale : {elapsed}s")
    print(f"Acceptation : {'PASS' if report_json['acceptance']['all_pass'] else 'FAIL'}")

    return report_json


if __name__ == "__main__":
    run_audit()
