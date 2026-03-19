# Movie Recommendation System (Content-based)

This repository contains a content-based movie recommendation experiment built from TMDB movie metadata and MovieLens ratings. The project computes text embeddings for movies, builds a FAISS index for fast similarity search, and evaluates recommendation quality using MovieLens ratings.

Files of interest

- `content_based (1).ipynb` — Jupyter notebook that contains data cleaning, generation of `metdata` (movie metadata text), embedding computation (sentence-transformers), FAISS index creation, and an evaluation pipeline (user train/test split, rating-weighted user embeddings, Precision/Recall/HitRate/NDCG evaluation).
- `faiss_recommendations.pkl` — Pickle file produced by the notebook (expected keys: `df_full`, `df3`, `similarity_scores`, `similarity_indices`). The notebook also contains code to build and save this file.
- `app.py` — Simple CLI utility to load `faiss_recommendations.pkl`, rebuild a FAISS index from `df3` embeddings, and query for similar movies by TMDB id or MovieLens id.

Prerequisites

- Python 3.8+ recommended
- On Windows, install packages with PowerShell. Example:

```powershell
python -m pip install -r requirements.txt
```

Notes on `faiss` on Windows

- The notebook uses `faiss` for nearest-neighbor search. The `requirements.txt` lists `faiss-cpu`. Installing FAISS on Windows may require prebuilt wheels for your Python version; if `pip install faiss-cpu` fails, consult FAISS docs or install via conda if that is available.

Quick start (CLI)

1. Ensure `faiss_recommendations.pkl` is present in the project root (produced by the notebook). The `app.py` will load this file and rebuild the FAISS index from `df3`.

2. Example usage (PowerShell):

```powershell
# install dependencies
python -m pip install -r requirements.txt

# show help
python app.py --help

# query top 10 neighbors for a TMDB id (replace 299534 with a TMDB id present in df3)
python app.py --movie-id 299534 --topk 10

# query by MovieLens id (if df3 contains movielens mapping)
python app.py --movielens-id 122 --topk 10
```

What the CLI does

- Loads `faiss_recommendations.pkl` and reads `df3` (expected to contain columns `id`, `title`, `embedding`, and optionally `movielensId`).
- Rebuilds a FAISS `IndexFlatIP` index from normalized embeddings and executes similarity queries.
- Prints top-K similar movies (TMDB id and title) to stdout.

If you want a web interface (Streamlit / Flask), I can add a small app next — tell me which you prefer.

Acknowledgements

- Embeddings generated using `sentence-transformers` (the notebook used `all-MiniLM-L6-v2`).
- Evaluation uses MovieLens ratings (files are under `movieslens/` in the repo).
