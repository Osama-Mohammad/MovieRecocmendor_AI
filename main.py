import numpy as np
import matplotlib.pyplot as plt
from sklearn import svm, datasets
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, accuracy_score, ConfusionMatrixDisplay
from sklearn.svm import SVC
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Load dataset
df = pd.read_csv("data/tmdb-movies.csv")

print(df.columns)

# 2. Rename 'original_title' to 'title' for consistency
df = df.rename(columns={'original_title': 'title'})


# 3. Select only needed columns
df = df[['id', 'title', 'genres', 'keywords', 'overview', 'cast', 'director']]

# 4. Fill missing values
df = df.fillna("")

# 5. Combine features into one text field
df['combined'] = (
    df['genres'] + " " +
    df['keywords'] + " " +
    df['cast'] + " " +
    df['director'] + " " +
    df['overview']
)

# 6. Convert text to vectors (TF-IDF)
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['combined'])

# 7. Compute cosine similarity between all movies
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# 8. Build reverse lookup: movie title → index
indices = pd.Series(df.index, index=df['title']).drop_duplicates()

# 9. Recommendation function
def recommend(selected_titles, top_n=10):
    # Get indices of selected movies
    idxs = [indices[title] for title in selected_titles if title in indices]
    if not idxs:
        return []

    # Average similarity scores across selected movies
    sim_scores = sum([cosine_sim[idx] for idx in idxs]) / len(idxs)

    # Get indices of most similar movies
    similar_indices = sim_scores.argsort()[-top_n-1:][::-1]

    # Exclude the selected movies themselves
    similar_indices = [i for i in similar_indices if i not in idxs]

    # Return recommended movie titles
    return df['title'].iloc[similar_indices[:top_n]].tolist()

# 🔥 Example usage
print(recommend(["Inception", "The Dark Knight", "Interstellar"]))