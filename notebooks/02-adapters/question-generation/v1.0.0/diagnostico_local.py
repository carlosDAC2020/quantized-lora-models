"""Diagnostico LOCAL de una corrida de QA, sin GPU, sin torch y sin embeddings.

Es la version de escritorio de `diagnostico_corrida.ipynb`: el notebook corre en Colab y re-puntua
con EmbeddingGemma (la metrica exacta del gate); este script corre en la maquina local con solo
stdlib y produce el diagnostico ESTRUCTURAL, que es el que resolvio el caso de la 1ra corrida.

Requisito: bajar de Drive los dos checkpoints de predicciones de la corrida y dejarlos en
`tmp_diag/` en la raiz del repo:

    ltv-LoRa-adapters/adapters/qa/v1.0.0/outputs_multilabel_v1_seed42_ep1_r8/eval_parcial.jsonl
    ltv-LoRa-adapters/adapters/qa/v1.0.0/baseline_zeroshot_multilabel_v1/baseline_parcial.jsonl

Uso:
    py Notebooks/_colab/qa/v1.0.0/diagnostico_local.py

Que responde
------------
1. Si el delta del gate es una regresion real o un artefacto de que la metrica era recall puro
   (`suma_emparejadas / n_reales`), que premia generar de mas. Re-puntua las mismas predicciones
   en 4 variantes (recall, precision, F1, recall recortado) con un PROXY LEXICO de similitud
   (F1 de tokens de contenido) en vez de EmbeddingGemma: los valores absolutos no son comparables
   con el gate, pero la comparacion base-vs-adaptador si lo es, porque el sesgo que se investiga
   es estructural (cuantas preguntas genera cada lado), no semantico.
2. Cuanto del gap se explica por el conteo de preguntas y cuanto por calidad.
3. Si el adaptador colapso a plantillas (diversidad, longitud, preguntas meta) y si sus preguntas
   siguen ancladas al claim.

Resultados sobre la 1ra corrida (seed=42, sin mascara de loss), que motivaron el cambio de gate:
  - 168 de 1,002 preguntas reales (16.8%) sin pareja posible para el adaptador, contra 8 (0.8%)
    del base -> ~-0.121 de los -0.140 de gap es atribuible al conteo, solo ~-0.023 a calidad.
  - precision +0.044 A FAVOR del adaptador, F1 en empate (-0.007).
  - solo 56.7% de preguntas unicas (humanas 98.6%), 30.6% de <=5 palabras, 10.5% de preguntas
    meta (humanas 2.3%, base 0.0%).

Emparejamiento optimo por fuerza bruta (matrices de a lo sumo 5x4): equivalente al hungaro.
"""
import json
import re
from collections import Counter
from itertools import permutations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]      # .../Notebooks/_colab/qa/v1.0.0/ -> raiz del repo
AD = ROOT / "tmp_diag" / "eval_parcial.jsonl"
BASE = ROOT / "tmp_diag" / "baseline_parcial.jsonl"
EVAL = ROOT / "databases" / "qa" / "eval_multilabel_averitec_dev.jsonl"

for _r in (AD, BASE, EVAL):
    if not _r.exists():
        raise SystemExit(f"falta {_r} -- ver el encabezado de este archivo para saber que bajar de Drive")

VACIAS = set("""a an the of in on at to for from by with and or but is are was were be been being
this that these those it its as not no than then there their they he she his her have has had do
does did what when who whom which why how much many will would could should any there""".split())


def leer(f):
    return [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]


def contenido(t):
    return [w for w in re.findall(r"[a-z0-9']+", t.lower()) if w not in VACIAS and len(w) > 2]


def sim_lexica(a, b):
    """F1 de tokens de contenido entre dos preguntas (proxy de similitud semantica)."""
    ta, tb = Counter(contenido(a)), Counter(contenido(b))
    if not ta or not tb:
        return 0.0
    inter = sum((ta & tb).values())
    if inter == 0:
        return 0.0
    p, r = inter / sum(ta.values()), inter / sum(tb.values())
    return 2 * p * r / (p + r)


def mejor_emparejamiento(sim):
    """sim: lista de listas (n_gen x n_real). Devuelve la suma maxima del emparejamiento 1-a-1."""
    n_gen, n_real = len(sim), len(sim[0]) if sim else 0
    if n_gen == 0 or n_real == 0:
        return 0.0
    k = min(n_gen, n_real)
    mejor = 0.0
    if n_gen <= n_real:
        for combo in permutations(range(n_real), n_gen):
            mejor = max(mejor, sum(sim[i][combo[i]] for i in range(n_gen)))
    else:
        for combo in permutations(range(n_gen), n_real):
            mejor = max(mejor, sum(sim[combo[j]][j] for j in range(n_real)))
    return mejor


def variantes(gen, real):
    n_gen, n_real = len(gen), len(real)
    if n_real == 0:
        return None
    if n_gen == 0:
        return dict(recall=0.0, precision=0.0, f1=0.0, recall_recortado=0.0, sim_media_emparejada=0.0)
    sim = [[sim_lexica(g["question"], r["question"]) for r in real] for g in gen]
    total = mejor_emparejamiento(sim)
    rec, pre = total / n_real, total / n_gen
    f1 = 0.0 if rec + pre == 0 else 2 * rec * pre / (rec + pre)
    k = min(n_gen, n_real)
    tot_rec = mejor_emparejamiento(sim[:k])
    return dict(recall=rec, precision=pre, f1=f1, recall_recortado=tot_rec / n_real,
                sim_media_emparejada=total / k)


# --- autoverificacion del emparejamiento y de las variantes -------------------------------------
_q = lambda s: {"question": s}
_ident = [_q("who signed the treaty in 1999"), _q("how many people attended the summit")]
_v = variantes(_ident, _ident)
assert abs(_v["recall"] - 1.0) < 1e-9 and abs(_v["precision"] - 1.0) < 1e-9, _v
_v2 = variantes(_ident + [_q("zzz irrelevant filler text alpha"), _q("yyy another filler beta")], _ident)
assert abs(_v2["recall"] - 1.0) < 1e-9 and abs(_v2["precision"] - 0.5) < 1e-9, _v2
_v3 = variantes(_ident[:1], _ident)
assert abs(_v3["recall"] - 0.5) < 1e-9 and abs(_v3["precision"] - 1.0) < 1e-9, _v3
print("Autoverificacion OK: 2 perfectas + 2 de relleno -> recall 1.00 / precision 0.50 "
      "(el recall NO castiga generar de mas).\n")

ad = sorted(leer(AD), key=lambda r: r["i"])
base = sorted(leer(BASE), key=lambda r: r["i"])
ev = {r["claim_id"]: r for r in leer(EVAL)}
assert [r["claim_id"] for r in ad] == [r["claim_id"] for r in base]
N = len(ad)

pts_ad = [variantes(r["pred"], r["real"]) for r in ad]
pts_b = [variantes(r["pred"], r["real"]) for r in base]
med = lambda pts, c: sum(p[c] for p in pts) / len(pts)

print("=" * 88)
print(f"RE-PUNTUACION CON PROXY LEXICO (n={N}) — mismas predicciones, 4 variantes de la metrica")
print("=" * 88)
print(f"{'variante':<28}{'base':>9}{'adaptador':>11}{'delta':>9}   lectura")
for c, et, nota in [("recall", "Recall (gate actual)", "premia generar de mas"),
                    ("precision", "Precision", "castiga generar de mas"),
                    ("f1", "F1", "equilibrado"),
                    ("recall_recortado", "Recall recortado", "misma cantidad ambos lados"),
                    ("sim_media_emparejada", "Sim. media por pareja", "calidad pura de lo emparejado")]:
    b, a = med(pts_b, c), med(pts_ad, c)
    print(f"{et:<28}{b:>9.3f}{a:>11.3f}{a-b:>+9.3f}   {'adaptador MEJOR' if a > b else 'adaptador peor':<16} ({nota})")

# --- descomposicion del gap real del gate (con los numeros de EmbeddingGemma) -------------------
n_real_tot = sum(len(r["real"]) for r in ad)
sin_pareja_ad = sum(max(0, len(r["real"]) - len(r["pred"])) for r in ad)
sin_pareja_b = sum(max(0, len(r["real"]) - len(r["pred"])) for r in base)
GATE_BASE, GATE_AD = 0.750, 0.610
frac_ad = 1 - sin_pareja_ad / n_real_tot
frac_b = 1 - sin_pareja_b / n_real_tot
print("\n" + "=" * 88)
print("DESCOMPOSICION DEL GAP REAL DEL GATE (0.750 vs 0.610 medido con EmbeddingGemma)")
print("=" * 88)
print(f"Preguntas reales totales: {n_real_tot}")
print(f"  sin pareja posible -- base: {sin_pareja_b} ({100*sin_pareja_b/n_real_tot:.1f}%)  |  "
      f"adaptador: {sin_pareja_ad} ({100*sin_pareja_ad/n_real_tot:.1f}%)")
print(f"\nSi la calidad media de una pareja emparejada es s, entonces score ~ s * fraccion_emparejable:")
print(f"  base:      0.750 = s_b * {frac_b:.3f}  ->  s_b ~ {GATE_BASE/frac_b:.3f}")
print(f"  adaptador: 0.610 = s_a * {frac_ad:.3f}  ->  s_a ~ {GATE_AD/frac_ad:.3f}")
print(f"\n  gap observado en el gate           : {GATE_BASE-GATE_AD:+.3f}")
print(f"  gap atribuible al conteo           : {GATE_BASE - (GATE_BASE/frac_b)*frac_ad:+.3f}  "
      f"(lo que perderia el propio base si generara tan pocas como el adaptador)")
print(f"  gap residual de calidad (s_b - s_a): {GATE_BASE/frac_b - GATE_AD/frac_ad:+.3f}")
print("  (aproximacion: asume que s no depende de cuantas preguntas se generan; el base ademas")
print("   tiene ventaja de 'elegir la mejor de 4', que infla s_b -> el residuo real es aun menor)")

# --- diversidad ---------------------------------------------------------------------------------
print("\n" + "=" * 88)
print("DIVERSIDAD (colapso a plantillas?)")
print("=" * 88)
for nom, regs, campo in [("REAL", ad, "real"), ("BASE", base, "pred"), ("ADAPTADOR", ad, "pred")]:
    todas = [q["question"].strip() for r in regs for q in r[campo]]
    unicas = {t.lower() for t in todas}
    aperturas = Counter(" ".join(contenido(t)[:2]) for t in todas)
    largos = [len(t.split()) for t in todas]
    print(f"\n{nom}: {len(todas)} preguntas | unicas {len(unicas)} ({100*len(unicas)/len(todas):.1f}%) | "
          f"palabras/pregunta {sum(largos)/len(largos):.1f}")
    rep = [(t, c) for t, c in Counter(t.lower() for t in todas).most_common(3) if c > 1]
    print("   aperturas top:", ", ".join(f"'{k}'x{v}" for k, v in aperturas.most_common(4)))
    print("   repetidas entre claims:", (f"{rep[0][1]}x '{rep[0][0][:70]}'" if rep else "ninguna"))

# --- anclaje al claim ---------------------------------------------------------------------------
print("\n" + "=" * 88)
print("ANCLAJE AL CLAIM (se volvieron genericas?)")
print("=" * 88)
for nom, regs, campo in [("REAL", ad, "real"), ("BASE", base, "pred"), ("ADAPTADOR", ad, "pred")]:
    vals = []
    for r in regs:
        cw = set(contenido(ev[r["claim_id"]]["claim_text"]))
        if not cw:
            continue
        for q in r[campo]:
            qw = set(contenido(q["question"]))
            if qw:
                vals.append(len(qw & cw) / len(qw))
    print(f"  {nom:<12} solapamiento medio pregunta->claim: {sum(vals)/len(vals):.3f}  (n={len(vals)})")

# --- answer_type --------------------------------------------------------------------------------
print("\n" + "=" * 88)
print("ANSWER_TYPE")
print("=" * 88)
for nom, regs, campo in [("REAL", ad, "real"), ("BASE", base, "pred"), ("ADAPTADOR", ad, "pred")]:
    c = Counter(str(q.get("answer_type")) for r in regs for q in r[campo])
    tot = sum(c.values())
    print(f"  {nom:<12}", "  ".join(f"{k} {100*v/tot:.1f}%" for k, v in c.most_common()))
