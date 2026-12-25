# Elna eXpressive 850 — Picaje Automático de Bordado

Aplicación web local en **Ubuntu Linux** para digitalización automática y edición manual de bordado a partir de imágenes (`PNG`, `JPG`, `WEBP`), gráficos vectoriales (`SVG`) y texto/monogramas, optimizada para **Elna eXpressive 850** (`.JPX` y `.JEF`).

## Características Principales

- **Preprocesado inteligente (`backend/image_processor.py`):**
  - Detección automática del número de hilos (`auto_colors`) o reducción manual de 1 a 12 colores mediante **K-Means** con mapeo perceptual a la paleta oficial de hilos **Janome / Elna**.
  - Limpieza morfológica y extracción de polígonos **Shapely** con soporte real de agujeros internos.
- **Motor de puntadas profesional (`backend/stitch_engine.py`):**
  - **Compensación de encogimiento (*Pull Compensation*):** expansión en la dirección de la puntada y solape bajo contornos oscuros.
  - **Underlay (Refuerzo):** pespunte de borde interior y base perpendicular.
  - **Relleno Tatami:** escalonado de 5 filas estilo Wilcom, densidad y ángulo configurables.
  - **Plumetís / Micro-Plumetís:** columnas de satén direccionales (incluyendo lazos cerrados para fuentes huecas y trazos finos).
  - **Contornos:** pespunte `1×` o **Bean Stitch (`3×`)** con recorrido oculto por esqueleto Zhang-Suen.
  - **Control manual y asistente:** edición por capa y por pieza individual (`Tatami`, `Plumetís`, `Pespunte 1×/3×`, ángulo, densidad, engrosar, underlay, borrado por zona) más diagnósticos visuales con bocadillos.
- **Texto y monogramas (`backend/text_generator.py`):**
  - Fuentes del sistema, fuentes monograma y subida de fuentes propias (`.ttf`/`.otf`), alineación, escalado X/Y, rotación y marcos decorativos.
- **Exportación `.JPX` / `.JEF` (`backend/jpx_exporter.py`):**
  - Centrado automático en `(0, 0)`, validación de bastidores Elna/Janome y exportación nativa `.JPX` (formato Wilcom) y `.JEF`.

## Instalación y Arranque con Docker

```bash
cd /home/jcgm-dev/Proyectos/BORDADO
docker compose up -d --build
```

Después abre en tu navegador: **http://localhost:8750**

## Arranque Manual sin Docker

```bash
cd /home/jcgm-dev/Proyectos/BORDADO
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
./run.sh
```

## Inspeccionar un `.JPX` de referencia desde terminal

```bash
.venv/bin/python -m backend.jpx_exporter --inspect ruta/a/archivo.jpx
```

