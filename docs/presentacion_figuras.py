"""Figuras de la presentación que no salen tal cual de `artifacts/` o `docs/figuras/`.

Uso, desde la raíz del repo:  python docs/presentacion_figuras.py   →  docs/figuras/pres_*.png

- `pres_regimenes.png`: solo la gráfica de `eda_regimenes.png` (la tabla de abajo no se lee en una diapositiva).
- `pres_simulacion_abierta.png`: un cuadro de `artifacts/agent_simulation.gif` con una posición abierta (stop y
  take-profit visibles), porque el PDF no anima. El GIF se muestra en vivo.
"""

from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "docs" / "figuras"
GIF = ROOT / "artifacts" / "agent_simulation.gif"
OPEN_FRAME = 100  # 3-mar-2025 08:00: largo abierto desde las 05:00 con sus barreras


def main():
    regimes = Image.open(FIGURES / "eda_regimenes.png")
    regimes.crop((0, 120, regimes.width, 715)).save(FIGURES / "pres_regimenes.png", optimize=True)

    gif = Image.open(GIF)
    gif.seek(OPEN_FRAME)
    gif.convert("RGB").save(FIGURES / "pres_simulacion_abierta.png", optimize=True)
    print("docs/figuras/pres_*.png escritas")


if __name__ == "__main__":
    main()
