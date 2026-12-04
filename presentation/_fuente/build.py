"""Reconstruye ../index.html a partir de index.src.html y las fuentes de fonts/.

Uso:  python build.py   (desde presentacion/_fuente/)
La presentación no depende de datos externos: las estimaciones se calculan en el propio JS.
"""
import base64, json
from pathlib import Path

H = Path(__file__).parent
s = (H / "index.src.html").read_text(encoding="utf-8")
F = H / "fonts"
b64 = lambda p: base64.b64encode(next(F.rglob(p)).read_bytes()).decode()
s = s.replace("__FONT_INTER__", b64("inter-latin-wght-normal.woff2"))
s = s.replace("__FONT_SG__", b64("space-grotesk-latin-wght-normal.woff2"))
s = s.replace("__FONT_JBM__", b64("jetbrains-mono-latin-wght-normal.woff2"))
s = s.replace("__DATOS__", json.dumps({}))
out = H.parent / "index.html"
out.write_text(s, encoding="utf-8")
print(out, f"{out.stat().st_size/1e3:.0f} KB")
