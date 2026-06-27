# Hinglish Customer Support Bot

RAG-based support bot for Indian e-commerce. 
Queries in Hinglish,policy docs in English. 
Escalates automatically when confidence is low.

## Project structure

```
hinglish-bot/
├── data/
│   └── policy.md          
├── templates/
│   └── index.html         
├── rag.py                 
├── app.py                
├── setup.py               
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

Make sure Ollama is running with both models pulled:
```bash
ollama pull nomic-embed-text
ollama pull llama3.2
```

## Run

```bash
# Step 1 — ingest docs and calibrate threshold (once)
python setup.py

# Step 2 — start the server
python app.py
```

Open http://localhost:5000

## How to tune the threshold

`setup.py` prints scores for in-domain and out-of-domain queries.
Look at where the two groups cluster. Set `THRESHOLD_MEDIUM` in `rag.py`
to a value in the gap between them.

Typical ranges with nomic-embed-text + L2 distance:
  In-domain  →  0.4 – 0.9
  Out-domain →  1.1 – 1.8

## Updating the policy

Edit `data/policy.md`, then either:
- Re-run `python setup.py`, or
- Call `POST /ingest` while the server is running

## Confidence tiers

| Score range        | Tier   | Behaviour                           |
|--------------------|--------|-------------------------------------|
| < 0.75             | High   | Answer directly                     |
| 0.75 – 1.10        | Medium | Answer + "please verify" disclaimer |
| > 1.10             | Low    | Escalate to human agent             |