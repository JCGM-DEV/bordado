#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
  echo "[*] Creando entorno virtual Python en .venv..."
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install -r requirements.txt
fi

echo "[*] Iniciando servidor Elna 750 Picaje Automático en http://127.0.0.1:8750 ..."
exec .venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8750

