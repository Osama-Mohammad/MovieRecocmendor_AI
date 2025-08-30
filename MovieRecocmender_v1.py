from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import time

app = FastAPI()

# uvicorn MovieRecocmender:app --reload --host 0.0.0.0 --port 8000

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:9000",  # Laravel Livewire
        "http://127.0.0.1:9000",   # Laravel Livewire
        "http://localhost:8000",   # FastAPI itself
        "http://127.0.0.1:8000"    # FastAPI itself
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Load and prepare dataset - SHRINK IT even more
df = pd.read_csv("data/tmdb-movies.csv")
df = df.rename(columns={'original_title': 'title'})
df = df[['id', 'title', 'genres', 'keywords', 'overview', 'cast', 'director']]
df = df.fillna("")

# ⚡ REDUCE DATASET SIZE BY 90% - use only 10% of data for development
df = df.iloc[::10].copy().reset_index(drop=True)
print(f"Dataset size reduced to: {len(df)} movies")

df['combined'] = df['genres'] + " " + df['keywords'] + " " + df['cast'] + " " + df['director'] + " " + df['overview']

# Precompute TF-IDF matrix once with limited features
tfidf = TfidfVectorizer(stop_words='english', max_features=1000)  # Even fewer features
tfidf_matrix = tfidf.fit_transform(df['combined'])
print("TF-IDF matrix computed")

# ⚡ PRE-COMPUTE THE ENTIRE SIMILARITY MATRIX AT STARTUP (ONCE)
print("Precomputing cosine similarity matrix... (this may take a moment)")
start_time = time.time()
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
end_time = time.time()
print(f"Cosine similarity matrix computed in {end_time - start_time:.2f} seconds!")

# Precompute indices once
indices = pd.Series(df.index, index=df['title']).drop_duplicates()


class MoviesRequest(BaseModel):
    titles: list[str]
    top_n: int = 10


@app.post("/recommend")
def recommend_movies(req: MoviesRequest):
    # Get indices for requested titles
    idxs = []
    for title in req.titles:
        if title in indices:
            idxs.append(indices[title])

    if not idxs:
        return {"recommendations": []}

    # ⚡ USE PRE-COMPUTED MATRIX - INSTANT RESULTS!
    # Calculate average similarity scores using precomputed matrix
    sim_scores = np.mean([cosine_sim[idx] for idx in idxs], axis=0)

    # Get top N recommendations (excluding requested movies)
    similar_indices = np.argsort(sim_scores)[::-1]

    # Filter out requested movies and get top N
    recommended_indices = []
    for i in similar_indices:
        if i not in idxs:
            recommended_indices.append(i)
        if len(recommended_indices) >= req.top_n:
            break

    return {"recommendations": df['title'].iloc[recommended_indices].tolist()}