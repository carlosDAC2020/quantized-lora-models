"""Desglose de las preguntas generadas por TIPO de afirmacion (`claim_types`).

Complementa el gate. El gate mide parecido semantico contra las sub-preguntas humanas de
referencia y exige variedad; esto responde una pregunta distinta:

    ¿el modelo genera el TIPO de pregunta adecuado para cada TIPO de afirmacion,
    y ajusta su comportamiento segun el tipo, o produce siempre lo mismo?

Motivacion: el gate ancla a UN conjunto de preguntas humanas como si fuera la unica
descomposicion valida, y para la misma afirmacion hay muchas descomposiciones validas (por eso
el benchmark oficial de AVeriTeC abandono hu-METEOR: penalizaba caminos de evidencia distintos
pero validos, y el acuerdo humano-humano con esa metrica es 0.22-0.28). Este desglose NO depende
de la redaccion exacta: compara distribuciones de `answer_type` por tipo de afirmacion.

No sustituye al gate; es un diagnostico. Que la mezcla coincida no implica que las preguntas
sean buenas, pero que NO coincida si es evidencia de que el modelo no condiciona en el tipo.

Requisito: bajar de Drive los dos checkpoints de predicciones y dejarlos en `tmp_diag/` en la
raiz del repo (mismo requisito que `diagnostico_local.py`):

    adapters/qa/v1.0.0/<OUTPUT_DIR de la corrida>/eval_parcial.jsonl
    adapters/qa/v1.0.0/baseline_zeroshot_multilabel_v1/baseline_parcial.jsonl

El baseline se cachea en Drive y se reutiliza entre corridas, asi que ese archivo sirve para
cualquiera de ellas; el que cambia es `eval_parcial.jsonl`.

Uso:
    py Notebooks/_colab/qa/v1.0.0/analisis_por_tipo.py
"""
import io
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[4]
EVAL = RAIZ / "databases/qa/eval_multilabel_averitec_dev.jsonl"
PRED_ADAPTADOR = RAIZ / "tmp_diag/eval_parcial.jsonl"
PRED_BASE = RAIZ / "tmp_diag/baseline_parcial.jsonl"

TIPOS = ["Event/Property Claim", "Numerical Claim", "Causal Claim",
         "Quote Verification", "Position Statement"]
ANSWER_TYPES = ["Boolean", "Extractive", "Abstractive"]


def leer(p):
    if not p.exists():
        raise SystemExit(f"Falta {p}\nBaja los checkpoints de Drive a tmp_diag/ (ver el encabezado).")
    with io.open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def distribucion(contador, n):
    return {a: (contador.get(a, 0) / n if n else 0.0) for a in ANSWER_TYPES}


def acumular(registros, campo, tipos_de):
    """Cada claim aporta sus preguntas a CADA uno de sus tipos: la tarea es multi-etiqueta."""
    por_tipo = defaultdict(lambda: {"at": Counter(), "n_preg": 0, "n_claims": 0})
    for r in registros:
        for t in tipos_de[r["claim_id"]]:
            d = por_tipo[t]
            d["n_claims"] += 1
            for q in r[campo]:
                d["n_preg"] += 1
                d["at"][str(q.get("answer_type"))] += 1
    return por_tipo


def main():
    eval_rows = leer(EVAL)
    base = leer(PRED_BASE)
    adap = leer(PRED_ADAPTADOR)

    tipos_de = {r["claim_id"]: r["claim_types"] for r in eval_rows}
    if [r["claim_id"] for r in base] != [r["claim_id"] for r in adap]:
        raise SystemExit("Base y adaptador no estan alineados: son de corridas distintas.")
    faltantes = [r["claim_id"] for r in adap if r["claim_id"] not in tipos_de]
    if faltantes:
        raise SystemExit(f"{len(faltantes)} claims de las predicciones no estan en el eval.")
    print(f"Claims evaluados: {len(adap)}")

    fuentes = [("HUMANO", acumular(adap, "real", tipos_de)),
               ("BASE", acumular(base, "pred", tipos_de)),
               ("ADAPTADOR", acumular(adap, "pred", tipos_de))]

    print("\n" + "=" * 92)
    print("answer_type POR TIPO DE AFIRMACION  (Boolean / Extractive / Abstractive)")
    print("=" * 92)
    print(f"{'tipo de afirmacion':<22}{'claims':>8}{'HUMANO':>21}{'BASE':>21}{'ADAPTADOR':>21}")
    for t in TIPOS:
        celdas = []
        for _, por_tipo in fuentes:
            p = distribucion(por_tipo[t]["at"], por_tipo[t]["n_preg"])
            celdas.append(f"{p['Boolean']:.0%}/{p['Extractive']:.0%}/{p['Abstractive']:.0%}")
        print(f"{t:<22}{fuentes[0][1][t]['n_claims']:>8}"
              + "".join(f"{c:>21}" for c in celdas))

    print("\n" + "=" * 92)
    print("¿CAMBIA EL COMPORTAMIENTO SEGUN EL TIPO?  (rango entre tipos = max - min)")
    print("=" * 92)
    print(f"{'fuente':<14}" + "".join(f"{a:>15}" for a in ANSWER_TYPES) + f"{'rango medio':>14}")
    for nombre, por_tipo in fuentes:
        rangos = []
        for a in ANSWER_TYPES:
            vals = [distribucion(por_tipo[t]["at"], por_tipo[t]["n_preg"])[a] for t in TIPOS]
            rangos.append(max(vals) - min(vals))
        print(f"{nombre:<14}" + "".join(f"{r:>14.1%}" for r in rangos)
              + f"{sum(rangos)/len(rangos):>13.1%}")
    print("Un rango cercano a 0 significa que produce la misma mezcla sin importar la afirmacion.")

    print("\n" + "=" * 92)
    print("DISTANCIA A LA MEZCLA HUMANA POR TIPO  (0% identica, 100% sin solape)")
    print("=" * 92)
    hum = fuentes[0][1]
    print(f"{'tipo de afirmacion':<22}{'BASE':>10}{'ADAPTADOR':>12}")
    for t in TIPOS:
        h = distribucion(hum[t]["at"], hum[t]["n_preg"])
        fila = []
        for _, por_tipo in fuentes[1:]:
            m = distribucion(por_tipo[t]["at"], por_tipo[t]["n_preg"])
            fila.append(0.5 * sum(abs(h[a] - m[a]) for a in ANSWER_TYPES))
        print(f"{t:<22}{fila[0]:>9.1%}{fila[1]:>12.1%}")

    print("\n" + "=" * 92)
    print("PREGUNTAS POR AFIRMACION, Y VARIEDAD, SEGUN EL TIPO")
    print("=" * 92)
    print(f"{'tipo de afirmacion':<22}{'preg/claim (H/B/A)':>24}{'distintas (H/B/A)':>24}")
    for t in TIPOS:
        conteo = "/".join(f"{p[t]['n_preg']/p[t]['n_claims']:.2f}" for _, p in fuentes)
        variedad = []
        for registros, campo in [(adap, "real"), (base, "pred"), (adap, "pred")]:
            qs = [q["question"].strip().lower() for r in registros
                  if t in tipos_de[r["claim_id"]] for q in r[campo]]
            variedad.append(f"{len(set(qs))/max(1, len(qs)):.0%}")
        print(f"{t:<22}{conteo:>24}{'/'.join(variedad):>24}")

    print("\n" + "=" * 92)
    print("PREGUNTAS MAS REPETIDAS DEL ADAPTADOR EN CADA TIPO")
    print("=" * 92)
    for t in TIPOS:
        qs = Counter(q["question"].strip() for r in adap
                     if t in tipos_de[r["claim_id"]] for q in r["pred"])
        tot = sum(qs.values())
        print(f"{t:<22} " + " | ".join(f'"{q}" x{n} ({n/tot:.0%})' for q, n in qs.most_common(2)))


if __name__ == "__main__":
    sys.exit(main())
