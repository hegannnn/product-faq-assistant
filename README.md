# Vector-based Product FAQ Assistant

Ask a question in your own words and get matched to the closest FAQ entry —
no LLM involved, just embeddings + FAISS similarity search.

## How it works
1. Each FAQ question is converted into a vector using sentence-transformers
2. All vectors are stored in a FAISS index for fast similarity search
3. When you ask a question, it's converted into a vector too, and FAISS finds
   the closest matching FAQ question(s) by vector distance
4. The answer for the closest match is returned

## Run locally
```bash
pip install -r requirements.txt
python app.py
```

## Built with
- sentence-transformers (all-MiniLM-L6-v2)
- FAISS
- Gradio
- pandas
