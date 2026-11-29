import re
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

articles = pd.read_csv("articles.csv")
interactions = pd.read_csv("user_interactions.csv")
interactions["timestamp"] = pd.to_datetime(interactions["timestamp"])

articles["description"] = articles["description"].fillna("")
articles["tags"] = articles["tags"].fillna("")
articles["title"] = articles["title"].str.replace(r"<[^>]+>|https?://\S+|&amp; more|!!!", "", regex=True)
articles["title"] = articles["title"].str.replace(r"\s+", " ", regex=True).str.strip()


def clean_text(text):
    text = text.lower()
    text = re.sub(r"<[^>]+>|https?://\S+", " ", text)
    text = re.sub(r"[^a-z]", " ", text)
    return " ".join(text.split())


articles["text"] = articles["title"] + " " + articles["tags"] + " " + articles["description"]
articles["clean"] = articles["text"].apply(clean_text)

tfidf = TfidfVectorizer(stop_words="english")
X = tfidf.fit_transform(articles["clean"])
article_index = dict(zip(articles["article_id"], range(len(articles))))
weight_map = {"liked": 2, "read": 1, "skipped": 0}


def recommend(user_id, data, k=5):
    history = data[(data["user_id"] == user_id) & (data["interaction"] != "skipped")]
    if history.empty:
        return []
    rows = history["article_id"].map(article_index).values
    weights = history["interaction"].map(weight_map).values.astype(float)
    profile = np.asarray(X[rows].T @ weights).reshape(1, -1)
    scores = cosine_similarity(profile, X)[0]
    seen = set(data[data["user_id"] == user_id]["article_id"])
    top = [i for i in scores.argsort()[::-1] if articles["article_id"][i] not in seen][:k]
    return [(articles["title"][i], scores[i]) for i in top]


popularity = interactions.assign(w=interactions["interaction"].map(weight_map)).groupby("article_id")["w"].sum()
articles["popularity"] = articles["article_id"].map(popularity).fillna(0)


def recommend_new_user(categories=None, k=5):
    result = articles
    if categories:
        result = result[result["category"].isin(categories)]
    return result.sort_values("popularity", ascending=False)[["title", "category"]].head(k)
