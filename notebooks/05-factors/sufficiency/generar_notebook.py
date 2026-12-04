#!/usr/bin/env python3
"""Genera el notebook reproducible de validación zero-shot de Suficiencia.

Se mantiene como fuente legible porque editar JSON de Jupyter a mano dificulta revisar cambios.
Uso desde la raíz del repositorio:

    py -3 Notebooks/factores/suficiencia/generar_notebook.py
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from textwrap import dedent


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "01_validacion_embeddinggemma_qa.ipynb"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": dedent(text).strip() + "\n"}


def code(text: str, *, cell_id: str) -> dict:
    source = dedent(text).strip() + "\n"
    if not source.startswith("%"):
        ast.parse(source)
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cell_id,
        "metadata": {},
        "outputs": [],
        "source": source,
    }


cells = [
    md(
        """
        # Factor de Suficiencia — EmbeddingGemma QA vs. retrieval

        Este notebook **no entrena** ningún adaptador. Comprueba si el mismo EmbeddingGemma que ya
        calcula Dominio aporta una señal distinta al cambiar la instrucción oficial:

        - Dominio/retrieval: `task: search result | query:`
        - Answerability candidata para S: `task: question answering | query:`

        La prueba decisiva usa negativos difíciles del mismo claim: el fragmento comparte tema y
        estilo, pero responde otra subpregunta. Train se usa para derivar umbrales; dev se toca solo
        para evaluación. También se incluye DeBERTa-MNLI como experimento opcional.

        **Salida esperada:** métricas y scores guardados en
        `MyDrive/ltv-LoRa-adapters/outputs/suficiencia/`.
        """
    ),
    code(
        """
        %pip install -q -U sentence-transformers transformers accelerate scikit-learn pandas matplotlib huggingface_hub
        """,
        cell_id="install",
    ),
    md(
        """
        ## 1. Drive y autenticación

        El token se lee desde los secretos de Colab (`HF_TOKEN`). No se imprime ni se escribe en
        Drive. Antes de ejecutar, acepta la licencia de EmbeddingGemma con esa misma cuenta:
        <https://huggingface.co/google/embeddinggemma-300m>.
        """
    ),
    code(
        """
        from pathlib import Path
        from google.colab import drive, userdata
        from huggingface_hub import login

        drive.mount("/content/drive")

        DRIVE_ROOT = Path("/content/drive/MyDrive/ltv-LoRa-adapters")
        DATA_DIR = DRIVE_ROOT / "databases" / "suf"
        OUTPUT_DIR = DRIVE_ROOT / "outputs" / "suficiencia"
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        TRAIN_PATH = DATA_DIR / "validacion_suficiencia_train_v1.jsonl"
        DEV_PATH = DATA_DIR / "validacion_suficiencia_dev_v1.jsonl"
        QUESTIONS_PATH = DATA_DIR / "verdad_subpreguntas_v1.jsonl"
        CLAIMS_PATH = DATA_DIR / "verdad_claims_v1.jsonl"

        required = [TRAIN_PATH, DEV_PATH, QUESTIONS_PATH, CLAIMS_PATH]
        missing = [str(path) for path in required if not path.exists()]
        assert not missing, "Faltan archivos en Drive:\\n" + "\\n".join(missing)

        hf_token = userdata.get("HF_TOKEN")
        assert hf_token, "Crea el secreto HF_TOKEN en Colab y habilita acceso para este notebook."
        login(token=hf_token, add_to_git_credential=False)
        print("Drive y archivos verificados. Token recibido sin imprimirlo.")
        """,
        cell_id="drive-auth",
    ),
    md("## 2. Carga y controles del corpus"),
    code(
        """
        import json
        import math
        import random
        import time
        from collections import Counter

        import numpy as np
        import pandas as pd
        from sklearn.metrics import (
            average_precision_score,
            balanced_accuracy_score,
            confusion_matrix,
            precision_score,
            recall_score,
            roc_auc_score,
            roc_curve,
        )

        def load_jsonl(path):
            return pd.read_json(path, lines=True)

        train = load_jsonl(TRAIN_PATH)
        dev = load_jsonl(DEV_PATH)
        questions_truth = load_jsonl(QUESTIONS_PATH)
        claims_truth = load_jsonl(CLAIMS_PATH)

        required_pair_columns = {
            "pair_id", "claim_id", "split", "sub_pregunta", "snippet",
            "etiqueta", "tipo_de_negativo",
        }
        for name, frame, expected_split in [("train", train, "train"), ("dev", dev, "dev")]:
            missing_columns = required_pair_columns - set(frame.columns)
            assert not missing_columns, f"{name}: faltan columnas {missing_columns}"
            assert set(frame["split"]) == {expected_split}
            assert set(frame["etiqueta"].unique()) == {0, 1}

        assert set(train["claim_id"]).isdisjoint(set(dev["claim_id"])), "Fuga de claim_id train/dev"
        assert (questions_truth["all_unanswerable"].sum() == 410)
        assert (claims_truth["is_not_enough_evidence"].sum() == 317)

        def describe_split(frame, name):
            print(f"{name}: {len(frame):,} filas, {frame['claim_id'].nunique():,} claims")
            print(frame.assign(tipo=frame["tipo_de_negativo"].fillna("positivo_gold"))["tipo"].value_counts())

        describe_split(train, "train")
        describe_split(dev, "dev")
        print("Verdad verificada: 410 all-Unanswerable y 317 NEI.")
        """,
        cell_id="load-data",
    ),
    md(
        """
        ## 3. Configuración experimental

        Los prefijos son los documentados en la tarjeta oficial. El documento se codifica una sola
        vez; lo que cambia entre las dos pruebas es la representación de la pregunta.
        """
    ),
    code(
        """
        import torch
        from sentence_transformers import SentenceTransformer

        MODEL_ID = "google/embeddinggemma-300m"
        SEARCH_PREFIX = "task: search result | query: "
        QA_PREFIX = "task: question answering | query: "
        DOCUMENT_PREFIX = "title: none | text: "
        BATCH_SIZE = 64
        DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

        print("Device:", DEVICE)
        embedding_model = SentenceTransformer(
            MODEL_ID,
            token=hf_token,
            device=DEVICE,
            model_kwargs={"torch_dtype": torch.bfloat16 if DEVICE == "cuda" else torch.float32},
        )
        print("Modelo cargado:", MODEL_ID)
        """,
        cell_id="load-embeddinggemma",
    ),
    md("## 4. Scores retrieval y Question Answering"),
    code(
        """
        def encode_unique(texts, prefix):
            values = [str(value) for value in texts]
            unique = list(dict.fromkeys(values))
            vectors = embedding_model.encode(
                [prefix + value for value in unique],
                batch_size=BATCH_SIZE,
                normalize_embeddings=True,
                show_progress_bar=True,
            )
            lookup = dict(zip(unique, vectors))
            return np.stack([lookup[value] for value in values])

        def score_embeddinggemma(frame):
            started = time.time()
            documents = encode_unique(frame["snippet"], DOCUMENT_PREFIX)
            search_queries = encode_unique(frame["sub_pregunta"], SEARCH_PREFIX)
            qa_queries = encode_unique(frame["sub_pregunta"], QA_PREFIX)
            result = frame.copy()
            result["score_retrieval"] = np.sum(search_queries * documents, axis=1)
            result["score_qa"] = np.sum(qa_queries * documents, axis=1)
            print(f"{len(frame):,} filas procesadas en {(time.time() - started) / 60:.1f} min")
            return result

        train_scored = score_embeddinggemma(train)
        dev_scored = score_embeddinggemma(dev)

        assert train_scored[["score_retrieval", "score_qa"]].notna().all().all()
        assert dev_scored[["score_retrieval", "score_qa"]].notna().all().all()
        """,
        cell_id="score-embeddinggemma",
    ),
    md("## 5. Métricas por tipo de negativo"),
    code(
        """
        HARD_TYPES = {
            "dificil_mismo_claim_otra_subpregunta",
            "dificil_mismo_claim_otra_subpregunta_2",
        }

        def subset_for_negative(frame, negative_type):
            return frame[(frame["etiqueta"] == 1) | (frame["tipo_de_negativo"] == negative_type)].copy()

        def score_metrics(frame, score_column):
            y = frame["etiqueta"].astype(int).to_numpy()
            scores = frame[score_column].to_numpy()
            return {
                "n": int(len(frame)),
                "n_positive": int(y.sum()),
                "n_negative": int((1 - y).sum()),
                "roc_auc": float(roc_auc_score(y, scores)),
                "pr_auc": float(average_precision_score(y, scores)),
                "positive_mean": float(scores[y == 1].mean()),
                "negative_mean": float(scores[y == 0].mean()),
            }

        def metrics_by_negative(frame, score_column):
            rows = []
            for negative_type in sorted(frame.loc[frame["etiqueta"] == 0, "tipo_de_negativo"].unique()):
                metrics = score_metrics(subset_for_negative(frame, negative_type), score_column)
                rows.append({"score": score_column, "negative_type": negative_type, **metrics})
            return pd.DataFrame(rows)

        dev_metrics = pd.concat(
            [metrics_by_negative(dev_scored, "score_retrieval"), metrics_by_negative(dev_scored, "score_qa")],
            ignore_index=True,
        )
        display(dev_metrics.style.format({"roc_auc": "{:.4f}", "pr_auc": "{:.4f}", "positive_mean": "{:.4f}", "negative_mean": "{:.4f}"}))
        """,
        cell_id="metrics-by-negative",
    ),
    md("## 6. Umbrales: derivar en train y congelar para dev"),
    code(
        """
        def derive_threshold_youden(frame, score_column):
            y = frame["etiqueta"].astype(int).to_numpy()
            scores = frame[score_column].to_numpy()
            fpr, tpr, thresholds = roc_curve(y, scores)
            best = int(np.nanargmax(tpr - fpr))
            return float(thresholds[best])

        def metrics_at_threshold(frame, score_column, threshold):
            y = frame["etiqueta"].astype(int).to_numpy()
            pred = (frame[score_column].to_numpy() >= threshold).astype(int)
            tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
            return {
                "score": score_column,
                "threshold_train": float(threshold),
                "balanced_accuracy_dev": float(balanced_accuracy_score(y, pred)),
                "precision_dev": float(precision_score(y, pred, zero_division=0)),
                "recall_dev": float(recall_score(y, pred, zero_division=0)),
                "specificity_dev": float(tn / (tn + fp)),
                "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
            }

        threshold_rows = []
        thresholds = {}
        for score_column in ["score_retrieval", "score_qa"]:
            threshold = derive_threshold_youden(train_scored, score_column)
            thresholds[score_column] = threshold
            threshold_rows.append(metrics_at_threshold(dev_scored, score_column, threshold))

        threshold_table = pd.DataFrame(threshold_rows)
        display(threshold_table.style.format({
            "threshold_train": "{:.6f}", "balanced_accuracy_dev": "{:.4f}",
            "precision_dev": "{:.4f}", "recall_dev": "{:.4f}", "specificity_dev": "{:.4f}",
        }))
        """,
        cell_id="thresholds",
    ),
    md(
        """
        ## 7. Prueba decisiva: ¿QA mejora a retrieval en negativos difíciles?

        El bootstrap remuestrea claims completos, nunca pares sueltos. El resultado principal es el
        intervalo de `AUC_QA - AUC_retrieval`.
        """
    ),
    code(
        """
        def hard_subset(frame):
            return frame[(frame["etiqueta"] == 1) | (frame["tipo_de_negativo"].isin(HARD_TYPES))].copy()

        def bootstrap_auc_difference(frame, n_boot=1000, seed=42):
            data = hard_subset(frame)
            claim_ids = data["claim_id"].drop_duplicates().to_numpy()
            grouped = {claim_id: group for claim_id, group in data.groupby("claim_id", sort=False)}
            rng = np.random.default_rng(seed)
            differences = []
            for _ in range(n_boot):
                sampled = rng.choice(claim_ids, size=len(claim_ids), replace=True)
                sample = pd.concat([grouped[claim_id] for claim_id in sampled], ignore_index=True)
                if sample["etiqueta"].nunique() < 2:
                    continue
                y = sample["etiqueta"].to_numpy()
                auc_search = roc_auc_score(y, sample["score_retrieval"])
                auc_qa = roc_auc_score(y, sample["score_qa"])
                differences.append(auc_qa - auc_search)
            values = np.asarray(differences)
            point_y = data["etiqueta"].to_numpy()
            point = roc_auc_score(point_y, data["score_qa"]) - roc_auc_score(point_y, data["score_retrieval"])
            return {
                "n_claims": int(len(claim_ids)),
                "n_bootstrap": int(len(values)),
                "auc_difference_qa_minus_retrieval": float(point),
                "ci95_low": float(np.quantile(values, 0.025)),
                "ci95_high": float(np.quantile(values, 0.975)),
            }

        bootstrap_result = bootstrap_auc_difference(dev_scored)
        print(json.dumps(bootstrap_result, indent=2))

        if bootstrap_result["ci95_low"] > 0:
            print("Resultado: QA aporta una mejora positiva sobre retrieval en negativos difíciles.")
        elif bootstrap_result["ci95_high"] < 0:
            print("Resultado: QA rinde peor que retrieval en negativos difíciles.")
        else:
            print("Resultado: inconcluso; el intervalo incluye cero.")
        """,
        cell_id="bootstrap",
    ),
    md("## 8. Techo de answerability contra `Unanswerable` y NEI"),
    code(
        """
        print("Subpreguntas all-Unanswerable:", int(questions_truth["all_unanswerable"].sum()))
        print("Claims Not Enough Evidence:", int(claims_truth["is_not_enough_evidence"].sum()))

        oracle = claims_truth.copy()
        oracle["coverage"] = np.where(
            oracle["n_questions"] > 0,
            oracle["n_answerable_questions"] / oracle["n_questions"],
            0.0,
        )
        oracle["sufficient_label"] = 1 - oracle["is_not_enough_evidence"].astype(int)
        oracle_train = oracle[oracle["split"] == "train"]
        oracle_dev = oracle[oracle["split"] == "dev"]
        oracle_threshold = derive_threshold_youden(
            oracle_train.rename(columns={"sufficient_label": "etiqueta", "coverage": "oracle_score"}),
            "oracle_score",
        )
        oracle_metrics = metrics_at_threshold(
            oracle_dev.rename(columns={"sufficient_label": "etiqueta", "coverage": "oracle_score"}),
            "oracle_score",
            oracle_threshold,
        )
        nei_full_coverage = oracle_dev[
            (oracle_dev["is_not_enough_evidence"] == 1) & (oracle_dev["coverage"] == 1.0)
        ]
        print("Umbral oracle derivado en train:", oracle_threshold)
        print("Métricas dev:", json.dumps(oracle_metrics, indent=2))
        print("NEI dev con 100% de subpreguntas answerable:", len(nei_full_coverage), "/ 35")
        """,
        cell_id="oracle",
    ),
    md(
        """
        ## 9. DeBERTa-MNLI — experimento opcional

        DeBERTa no recibe la pregunta como hipótesis. Se usa una hipótesis metalingüística fija. Es
        una sonda exploratoria y sus resultados no deben confundirse con el factor I normal.

        La ejecución completa procesa train y dev para conservar el protocolo train→dev. Si el
        tiempo de Colab es limitado, cambia `RUN_DEBERTA` a `False`; no reduzcas datos y presentes
        la muestra como resultado definitivo.
        """
    ),
    code(
        """
        RUN_DEBERTA = True
        DEBERTA_ID = "microsoft/deberta-large-mnli"
        DEBERTA_BATCH_SIZE = 16 if DEVICE == "cuda" else 2
        NLI_HYPOTHESIS = "The passage provides enough information to answer the question."

        deberta_results = None
        if RUN_DEBERTA:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(DEBERTA_ID)
            nli_model = AutoModelForSequenceClassification.from_pretrained(DEBERTA_ID).to(DEVICE).eval()
            labels = {int(key): str(value).lower() for key, value in nli_model.config.id2label.items()}
            entail_id = next(key for key, value in labels.items() if "entail" in value)
            contradiction_id = next(key for key, value in labels.items() if "contrad" in value)

            def score_deberta(frame):
                premises = [
                    f"Question: {question}\\nPassage: {snippet}"
                    for question, snippet in zip(frame["sub_pregunta"], frame["snippet"])
                ]
                entailment, binary = [], []
                with torch.inference_mode():
                    for start in range(0, len(frame), DEBERTA_BATCH_SIZE):
                        batch_premises = premises[start:start + DEBERTA_BATCH_SIZE]
                        encoded = tokenizer(
                            batch_premises,
                            [NLI_HYPOTHESIS] * len(batch_premises),
                            padding=True,
                            truncation=True,
                            max_length=512,
                            return_tensors="pt",
                        ).to(DEVICE)
                        probabilities = nli_model(**encoded).logits.softmax(dim=-1)
                        ent = probabilities[:, entail_id]
                        con = probabilities[:, contradiction_id]
                        entailment.extend(ent.cpu().tolist())
                        binary.extend((ent / (ent + con).clamp_min(1e-12)).cpu().tolist())
                result = frame.copy()
                result["score_deberta_entailment"] = entailment
                result["score_deberta_binary"] = binary
                return result

            train_deberta = score_deberta(train)
            dev_deberta = score_deberta(dev)
            deberta_results = {}
            for score_column in ["score_deberta_entailment", "score_deberta_binary"]:
                threshold = derive_threshold_youden(train_deberta, score_column)
                deberta_results[score_column] = {
                    "threshold_and_dev": metrics_at_threshold(dev_deberta, score_column, threshold),
                    "dev_by_negative": metrics_by_negative(dev_deberta, score_column).to_dict(orient="records"),
                }
            display(pd.concat([
                metrics_by_negative(dev_deberta, "score_deberta_entailment"),
                metrics_by_negative(dev_deberta, "score_deberta_binary"),
            ], ignore_index=True))
        else:
            print("DeBERTa omitido por configuración; EmbeddingGemma sigue siendo una corrida válida.")
        """,
        cell_id="deberta",
    ),
    md("## 10. Guardar resultados y decisión"),
    code(
        """
        def records_json_safe(frame):
            return json.loads(frame.to_json(orient="records"))

        report = {
            "models": {"embeddinggemma": MODEL_ID, "deberta": DEBERTA_ID if RUN_DEBERTA else None},
            "prefixes": {"retrieval": SEARCH_PREFIX, "question_answering": QA_PREFIX, "document": DOCUMENT_PREFIX},
            "counts": {"train_rows": len(train), "dev_rows": len(dev)},
            "embeddinggemma_dev_by_negative": records_json_safe(dev_metrics),
            "embeddinggemma_thresholds": records_json_safe(threshold_table),
            "bootstrap_hard_qa_minus_retrieval": bootstrap_result,
            "oracle": {
                "threshold_train": oracle_threshold,
                "dev_metrics": oracle_metrics,
                "nei_dev_full_coverage": len(nei_full_coverage),
            },
            "deberta": deberta_results,
        }

        report_path = OUTPUT_DIR / "resultado_validacion_suficiencia_v1.json"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

        score_columns = [
            "pair_id", "claim_id", "sub_pregunta", "etiqueta", "tipo_de_negativo",
            "score_retrieval", "score_qa",
        ]
        dev_scored[score_columns].to_csv(
            OUTPUT_DIR / "scores_dev_embeddinggemma_suficiencia_v1.csv.gz",
            index=False,
            compression="gzip",
        )

        print("Resultado guardado:", report_path)
        print("Revisa especialmente bootstrap_hard_qa_minus_retrieval.")
        print("Ningún resultado de este notebook crea o publica un adaptador LoRA.")
        """,
        cell_id="save",
    ),
]


notebook = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"name": OUTPUT.name, "provenance": []},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUTPUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(f"Generado: {OUTPUT}")
print(f"Celdas: {len(cells)}")
