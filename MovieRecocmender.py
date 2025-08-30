# recommend_api.py
from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

# uvicorn MovieRecocmender:app --reload --host 0.0.0.0 --port 8000

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:9000",  # Laravel port
        "http://127.0.0.1:9000",   # Laravel port
        "http://localhost:8000",   # FastAPI port
        "http://127.0.0.1:8000"    # FastAPI port
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# Load and prepare dataset once (not on each request)
df = pd.read_csv("data/tmdb-movies.csv")
df = df.rename(columns={'original_title': 'title'})
df = df[['id', 'title', 'genres', 'keywords', 'overview', 'cast', 'director']]
df = df.fillna("")
df['combined'] = df['genres'] + " " + df['keywords'] + " " + df['cast'] + " " + df['director'] + " " + df['overview']
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['combined'])
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
indices = pd.Series(df.index, index=df['title']).drop_duplicates()

class MoviesRequest(BaseModel):
    titles: list[str]
    top_n: int = 10

@app.post("/recommend")
def recommend_movies(req: MoviesRequest):
    idxs = [indices[title] for title in req.titles if title in indices]
    if not idxs:
        return {"recommendations": []}

    sim_scores = sum([cosine_sim[idx] for idx in idxs]) / len(idxs)
    similar_indices = sim_scores.argsort()[-req.top_n-1:][::-1]
    similar_indices = [i for i in similar_indices if i not in idxs]

    return {"recommendations": df['title'].iloc[similar_indices[:req.top_n]].tolist()}