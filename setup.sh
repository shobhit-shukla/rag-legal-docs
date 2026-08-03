#!/bin/bash
# Runs once on HF Spaces startup before app.py launches.
# Downloads GDPR PDF and builds the ChromaDB index.

set -e

PDF="data/raw/gdpr.pdf"
CHROMA="data/chroma"

mkdir -p data/raw

# Skip if index already built (persistent storage on HF)
if [ -d "$CHROMA" ] && [ "$(ls -A $CHROMA)" ]; then
  echo "Index already exists, skipping build."
  exit 0
fi

# Download GDPR PDF if missing
if [ ! -f "$PDF" ]; then
  echo "GDPR PDF not found — please upload it to data/raw/gdpr.pdf in the HF Space Files tab."
  exit 1
fi

echo "Building index..."
python scripts/ingest.py
echo "Index ready."
