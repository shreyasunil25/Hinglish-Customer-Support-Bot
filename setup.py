"""
Run this once before starting the Flask app:
    python setup.py

It will:
  1. Ingest data/policy.md into ChromaDB
  2. Print threshold calibration scores so you can tune rag.py
"""

from rag_esc import ingest, calibrate_threshold

print("=== Step 1: Ingesting policy document ===")
vectorstore = ingest()

print("\n=== Step 2: Calibrating threshold ===")
calibrate_threshold(vectorstore)

print("\n✅ Done. Now run:  python app.py")