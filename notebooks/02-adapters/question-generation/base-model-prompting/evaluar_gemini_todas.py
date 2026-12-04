"""Reanuda el juicio Gemini de todas las salidas de una corrida QA completa.

No ejecuta Gemma ni lee el gold. Usa exactamente la rúbrica del notebook, registra
las generaciones inválidas y reutiliza juicios previos de prompts idénticos.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import threading
import time


DIMENSIONS = (
    "coherence", "claim_grounding", "aspect_coverage", "nonredundancy",
    "searchability", "type_alignment",
)
MODEL = "gemini-2.5-pro"
MAX_OUTPUT_TOKENS = 2048
THINKING_BUDGET = 512


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_rubric(notebook: Path) -> str:
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    found = []
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        source = cell["source"]
        tree = ast.parse(source if isinstance(source, str) else "".join(source))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "JUDGE_RUBRIC"
                for target in node.targets
            ):
                found.append(ast.literal_eval(node.value))
    assert len(found) == 1, "No se encontró una única rúbrica en el notebook"
    return found[0]


def validate_assessment(assessment: dict, question_count: int) -> dict:
    for dimension in DIMENSIONS:
        score = assessment.get(dimension)
        if type(score) is not int or not 1 <= score <= 5:
            raise ValueError("judge score out of range")
    indices = assessment.get("unnecessary_question_indices")
    if not isinstance(indices, list) or len(set(indices)) != len(indices) or any(
        type(index) is not int or not 1 <= index <= question_count for index in indices
    ):
        raise ValueError("invalid question index")
    if not isinstance(assessment.get("critical_issues"), list):
        raise ValueError("invalid critical issues")
    return assessment


def summarise(rows: dict[tuple[str, str], dict], claims: list[str], variants: list[str],
              claim_types: dict[str, list[str]], output: Path) -> None:
    all_rows = list(rows.values())
    result = {
        "model": MODEL,
        "claims": len(claims),
        "variants": variants,
        "rows_expected": len(claims) * len(variants),
        "rows_recorded": len(all_rows),
        "complete": len(all_rows) == len(claims) * len(variants),
        "statuses": dict(Counter(row["status"] for row in all_rows)),
        "unique_judged_prompts": len({row["prompt_sha256"] for row in all_rows
                                      if row["status"] == "JUDGED"}),
        "by_variant": {},
        "by_claim_type": {},
        "paired": {},
        "usage_scope": "Solicitudes nuevas de este script; excluye juicios reutilizados de la muestra previa.",
        "usage_totals": {},
    }
    for variant in variants:
        subset = [rows[(claim, variant)] for claim in claims if (claim, variant) in rows]
        judged = [row["assessment"] for row in subset if row["status"] == "JUDGED"]
        result["by_variant"][variant] = {
            "statuses": dict(Counter(row["status"] for row in subset)),
            "judge_coverage": len(judged) / len(claims),
            "mean_scores_on_judged": {
                dimension: sum(item[dimension] for item in judged) / len(judged)
                if judged else None for dimension in DIMENSIONS
            },
            "mean_unnecessary_on_judged": sum(
                len(item["unnecessary_question_indices"]) for item in judged
            ) / len(judged) if judged else None,
        }
    for claim_type in sorted({item for types in claim_types.values() for item in types}):
        ids = [claim for claim in claims if claim_type in claim_types.get(claim, [])]
        profile = {"claims": len(ids), "by_variant": {}}
        for variant in variants:
            judged = [rows[(claim, variant)]["assessment"] for claim in ids
                      if (claim, variant) in rows and rows[(claim, variant)]["status"] == "JUDGED"]
            profile["by_variant"][variant] = {
                "judged": len(judged),
                "mean_scores": {dimension: sum(item[dimension] for item in judged) / len(judged)
                                if judged else None for dimension in DIMENSIONS},
            }
        result["by_claim_type"][claim_type] = profile
    comparisons = (
        ("compact_schema_2_5", "historical_schema_2_4"),
        ("typed_schema_4_5", "typed_schema_2_5"),
        ("typed_thinking_4_5", "typed_budget_4_5"),
    )
    for left, right in comparisons:
        paired = [(rows[(claim, left)]["assessment"], rows[(claim, right)]["assessment"])
                  for claim in claims if (claim, left) in rows and (claim, right) in rows
                  and rows[(claim, left)]["status"] == "JUDGED"
                  and rows[(claim, right)]["status"] == "JUDGED"]
        result["paired"][f"{left} - {right}"] = {
            "claims": len(paired),
            "left_minus_right": {
                dimension: sum(a[dimension] - b[dimension] for a, b in paired) / len(paired)
                if paired else None for dimension in DIMENSIONS
            },
            "unnecessary_question_count_delta": sum(
                len(a["unnecessary_question_indices"]) - len(b["unnecessary_question_indices"])
                for a, b in paired
            ) / len(paired) if paired else None,
        }
    for field in ("prompt_token_count", "candidates_token_count", "thoughts_token_count",
                  "total_token_count"):
        values = [row["usage"][field] for row in all_rows
                  if isinstance(row.get("usage"), dict) and isinstance(row["usage"].get(field), int)]
        result["usage_totals"][field] = {"reported_requests": len(values), "tokens": sum(values)}
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Carpeta local con generations.jsonl y auditoria_manual.csv")
    parser.add_argument("--notebook", type=Path,
                        default=Path(__file__).with_name("01_validacion_prompting_qa.ipynb"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--max-new", type=int, default=None,
                        help="Límite de llamadas nuevas para una prueba; omitir para todas")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    assert args.workers >= 1
    root = args.run_dir.resolve()
    generations_path = root / "generations.jsonl"
    audit_path = root / "auditoria_manual.csv"
    sample_path = root / "sample_assessments.jsonl"
    sample_manifest_path = root / "sample_manifest.json"
    assert all(path.is_file() for path in
               (generations_path, audit_path, sample_path, sample_manifest_path))

    generations = read_jsonl(generations_path)
    with audit_path.open(encoding="utf-8-sig", newline="") as stream:
        audit = list(csv.DictReader(stream))
    audit_by_key = {(row["claim_id"], row["variant"]): row for row in audit}
    variants = list(dict.fromkeys(row["variant"] for row in generations))
    claims = list(dict.fromkeys(row["claim_id"] for row in generations))
    assert len(generations) == len(claims) * len(variants)
    assert len({(row["claim_id"], row["variant"]) for row in generations}) == len(generations)
    claim_types = {row["claim_id"]: row["claim_types"].split(" | ") for row in audit}
    rubric = load_rubric(args.notebook)
    rubric_hash = hashlib.sha256(rubric.encode()).hexdigest()
    sample_manifest = json.loads(sample_manifest_path.read_text(encoding="utf-8"))
    assert sample_manifest["model"] == MODEL
    assert sample_manifest["rubric_sha256"] == rubric_hash
    assert sample_manifest["generation_sha256"] == sha256(generations_path)
    assert sample_manifest["max_output_tokens"] == MAX_OUTPUT_TOKENS
    assert sample_manifest["thinking_budget_25"] == THINKING_BUDGET
    assert sample_manifest["gold_sent"] is False

    output_dir = root / "complete_judgement"
    output_path = output_dir / "assessments.jsonl"
    manifest_path = output_dir / "manifest.json"
    summary_path = output_dir / "summary.json"
    manifest = {
        "model": MODEL, "variants": variants, "claims": len(claims),
        "rubric_sha256": rubric_hash, "generation_sha256": sha256(generations_path),
        "audit_sha256": sha256(audit_path), "max_output_tokens": MAX_OUTPUT_TOKENS,
        "thinking_budget_25": THINKING_BUDGET, "gold_sent": False,
        "deduplicate_identical_prompts": True,
    }
    if manifest_path.exists():
        assert json.loads(manifest_path.read_text(encoding="utf-8")) == manifest
    elif not args.dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    completed = {(row["claim_id"], row["variant"]): row for row in read_jsonl(output_path)
                 if row["status"] in ("JUDGED", "GENERATION_INVALID")}
    sample_cache = {}
    for row in read_jsonl(sample_path):
        if row["status"] != "JUDGED":
            continue
        key = (row["claim_id"], row["variant"])
        generation = next(item for item in generations if
                          (item["claim_id"], item["variant"]) == key)
        validate_assessment(row["assessment"], len(generation["pred"]))
        sample_cache[row["prompt_sha256"]] = row

    groups = defaultdict(list)
    invalid = []
    for generation in generations:
        key = (generation["claim_id"], generation["variant"])
        if key in completed:
            continue
        if generation["status"] != "OK":
            invalid.append({"claim_id": key[0], "variant": key[1],
                            "generation_status": generation["status"],
                            "status": "GENERATION_INVALID", "judge_model": MODEL,
                            "assessment": None, "usage": None, "error": None})
            continue
        source = audit_by_key[key]
        payload = {"claim": source["claim"], "claim_types": source["claim_types"].split(" | "),
                   "questions": [question["question"] for question in generation["pred"]]}
        prompt = rubric + "\nINPUT_JSON:\n" + json.dumps(payload, ensure_ascii=False)
        prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()
        groups[prompt_hash].append((generation, prompt))

    local_cache = {row["prompt_sha256"]: row for row in completed.values()
                   if row["status"] == "JUDGED"}
    cached = {**sample_cache, **local_cache}
    remaining = {key: group for key, group in groups.items() if key not in cached}
    print(json.dumps({"claims": len(claims), "variants": variants,
                      "generation_rows": len(generations),
                      "invalid_to_record": len(invalid), "unique_prompts": len(groups),
                      "cached_prompts": len(groups) - len(remaining),
                      "new_api_calls": len(remaining)}, ensure_ascii=False), flush=True)
    if args.dry_run:
        return

    vendor = root / ".vendor"
    if vendor.is_dir():
        sys.path.insert(0, str(vendor))
    from google import genai
    from google.genai import types
    from pydantic import BaseModel

    class JudgeAssessment(BaseModel):
        coherence: int
        claim_grounding: int
        aspect_coverage: int
        nonredundancy: int
        searchability: int
        type_alignment: int
        unnecessary_question_indices: list[int]
        critical_issues: list[str]
        rationale: str

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    assert api_key, "Falta GEMINI_API_KEY o GOOGLE_API_KEY en el entorno"
    thread_local = threading.local()

    def request(prompt_hash: str, group: list[tuple[dict, str]]) -> tuple[str, dict]:
        if not hasattr(thread_local, "client"):
            thread_local.client = genai.Client(api_key=api_key)
        generation, prompt = group[0]
        for attempt in range(6):
            try:
                response = thread_local.client.models.generate_content(
                    model=MODEL, contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0, max_output_tokens=MAX_OUTPUT_TOKENS,
                        response_mime_type="application/json",
                        response_schema=JudgeAssessment,
                        thinking_config=types.ThinkingConfig(thinking_budget=THINKING_BUDGET),
                    ),
                )
                assessment = response.parsed
                if isinstance(assessment, dict):
                    assessment = JudgeAssessment.model_validate(assessment)
                elif not isinstance(assessment, JudgeAssessment):
                    assessment = JudgeAssessment.model_validate_json(response.text)
                validated = validate_assessment(assessment.model_dump(), len(generation["pred"]))
                usage = getattr(response, "usage_metadata", None)
                return prompt_hash, {"status": "JUDGED", "assessment": validated,
                                     "usage": usage.model_dump() if usage is not None else None,
                                     "error": None}
            except Exception as exc:
                code = getattr(exc, "code", None)
                retryable = code in (429, 500, 502, 503, 504) or isinstance(exc, (TimeoutError, ConnectionError))
                if retryable and attempt < 5:
                    time.sleep(min(60, 2 ** (attempt + 1)) + random.random())
                    continue
                return prompt_hash, {"status": "JUDGE_ERROR", "assessment": None,
                                     "usage": None, "error": type(exc).__name__,
                                     "error_code": code}
        raise AssertionError("unreachable")

    def write_group(stream, prompt_hash: str, group: list[tuple[dict, str]], result: dict,
                    origin: str) -> None:
        for position, (generation, _) in enumerate(group):
            key = (generation["claim_id"], generation["variant"])
            if key in completed:
                continue
            row = {"claim_id": key[0], "variant": key[1],
                   "generation_status": generation["status"], "judge_model": MODEL,
                   "prompt_sha256": prompt_hash, "status": result["status"],
                   "assessment": result["assessment"],
                   "usage": result.get("usage") if position == 0 and origin == "api" else None,
                   "error": result.get("error"), "error_code": result.get("error_code"),
                   "origin": origin}
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            completed[key] = row
        stream.flush()

    with output_path.open("a", encoding="utf-8") as stream:
        for row in invalid:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            completed[(row["claim_id"], row["variant"])] = row
        stream.flush()
        for prompt_hash, group in groups.items():
            if prompt_hash in cached:
                write_group(stream, prompt_hash, group, cached[prompt_hash], "prior_judgement")
        jobs = list(remaining.items())
        if args.max_new is not None:
            jobs = jobs[:args.max_new]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(request, prompt_hash, group): (prompt_hash, group)
                       for prompt_hash, group in jobs}
            for done, future in enumerate(as_completed(futures), 1):
                prompt_hash, group = futures[future]
                _, result = future.result()
                write_group(stream, prompt_hash, group, result, "api")
                if done % 20 == 0 or done == len(jobs):
                    summary_path.parent.mkdir(parents=True, exist_ok=True)
                    summarise(completed, claims, variants, claim_types, summary_path)
                    print(json.dumps({"new_calls_done": done, "new_calls_total": len(jobs),
                                      "last_status": result["status"],
                                      "rows_recorded": len(completed)}), flush=True)
    summarise(completed, claims, variants, claim_types, summary_path)
    print(json.dumps({"summary": str(summary_path), "rows_recorded": len(completed),
                      "complete": len(completed) == len(generations)}), flush=True)


if __name__ == "__main__":
    main()
