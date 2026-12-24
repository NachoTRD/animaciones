#!/usr/bin/env bash
# Corre efectos.py con los mismos argumentos. Si faltan herramientas, avisa; solo las baja con --instalar.
# ANIMACIONES_PYTHON (opcional): usar ese Python en vez de buscar uno.
set -e
AQUI="$(cd "$(dirname "$0")" && pwd)"; CASA="${ANIMACIONES_HOME:-$HOME/.animaciones}"
sirve() { "$1" -c 'import sys,numpy,scipy,PIL,shutil
assert sys.version_info>=(3,9) and int(PIL.__version__.split(".")[0])>=10
if not shutil.which("ffmpeg"): import imageio_ffmpeg' >/dev/null 2>&1; }
PY=""
for p in "$ANIMACIONES_PYTHON" "$CASA/bin/python" "$CASA/Scripts/python.exe" python3 python; do
  if [ -n "$p" ] && command -v "$p" >/dev/null 2>&1 && sirve "$p"; then PY="$p"; break; fi
done
if [ -z "$PY" ]; then
  BASE=""; for p in python3 python; do if command -v "$p" >/dev/null 2>&1 && "$p" -c 'import sys; assert sys.version_info>=(3,9)' >/dev/null 2>&1; then BASE="$p"; break; fi; done
  if [ -z "$BASE" ]; then echo "Falta Python 3.9 o más nuevo. Se baja de https://www.python.org/downloads/"; exit 1; fi
  if [ "$1" != "--instalar" ]; then echo "FALTAN HERRAMIENTAS: hay que bajar unos 100 MB una sola vez, en $CASA. Con el OK de la persona, corré: animar.sh --instalar"; exit 3; fi
  echo "Primera vez: preparo las herramientas en $CASA (se bajan unos 100 MB, una sola vez)..."
  "$BASE" -m venv "$CASA"; PY="$CASA/bin/python"; [ -x "$PY" ] || PY="$CASA/Scripts/python.exe"
  "$PY" -m pip install --quiet --disable-pip-version-check numpy scipy "pillow>=10.1" imageio-ffmpeg
fi
if [ "$1" = "--instalar" ]; then echo "Herramientas listas."; exit 0; fi
exec "$PY" "$AQUI/efectos.py" "$@"
