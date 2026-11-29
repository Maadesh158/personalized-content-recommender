# Personalized Content Recommendation System (NLP, content-based)

Recommends the top 5 most relevant articles for a user from article text (title, description, tags) and the user's reading history, using **TF-IDF + cosine similarity**.

## Project structure

| File | Purpose |
|---|---|
| `generate_data.py` | Creates a synthetic `articles.csv` (120 articles) and `user_interactions.csv` (25 users, ~630 interactions). Skip it if the company supplies real CSVs. |
| `recommender.py` | Preprocessing, TF-IDF, recommender, evaluation, cold-start, CLI |
| `app.py` | Streamlit app |
| `data/` | `articles.csv`, `user_interactions.csv` |

## Setup and run

```bash
pip install -r requirements.txt
python generate_data.py                      # only if you have no dataset
python recommender.py --user U101            # recommendations for one user
python recommender.py --evaluate             # Precision@5 / Recall@5
streamlit run app.py                         # web UI
```

Using the company's data: put `articles.csv` and `user_interactions.csv` in `data/` with the columns `article_id, title, description, category, tags` and `user_id, article_id, interaction, timestamp`.

Sample output:

```
User ID: U101
Top 5 Recommendations:
1. Introduction to Sleep Science
   Similarity Score: 0.28
2. The Future of Natural Language Processing
   Similarity Score: 0.25
...
```

## Approach

1. **Preprocessing:** missing text becomes an empty string, HTML tags/URLs/entities are removed, text is lowercased, punctuation and digits are stripped, stop-words are removed. Title, tags and description are combined into one document; title and tags are repeated twice so they weigh more than the long description.
2. **Feature extraction:** `TfidfVectorizer` (unigrams + bigrams, sublinear TF). Each article becomes an L2-normalised sparse vector.
3. **Model:** content-based filtering. A **user profile** is the weighted average of the vectors of articles they interacted with (liked = +2, read = +1, skipped = -0.5), with exponential recency decay (30-day half-life). Cosine similarity between profile and every article gives the score.
4. **Personalization:** every article the user already interacted with is excluded; the rest are ranked by similarity.
5. **Evaluation:** per-user **temporal split** (oldest 70% train, newest 30% test). Relevant items = held-out `read`/`liked` articles. Precision@5 = hits/5, Recall@5 = hits/#relevant, averaged over users. A global-popularity baseline is reported for comparison.
6. **New users (cold start):** use the best signal available, in order:
   - **Stated interests** (free text at sign-up) -> TF-IDF similarity to the query, blended with popularity (0.8 / 0.2).
   - **Chosen categories** -> most popular articles in those categories.
   - **Nothing** -> recency-weighted popular articles, picked round-robin across categories for diversity.
   
   As soon as the user has a few interactions, the normal profile-based model takes over.

## Results (synthetic data)

| Metric | Value |
|---|---|
| Precision@5 | 0.328 |
| Recall@5 | 0.296 |
| Popularity baseline Precision@5 | 0.120 |

The model is about 2.7x better than recommending popular items. Numbers depend on the dataset; the synthetic data is cleaner than real data, so do not treat them as a production estimate.

## Limitations

- **Cold start and sparsity:** new users and brand-new articles with no interactions rely on the fallback strategy.
- **Lexical matching only:** TF-IDF cannot see synonyms or meaning ("car" vs "automobile"); tiny vocabularies make scores low (0.2-0.3 is typical here).
- **Filter bubble:** content-based filtering recommends more of the same and has no serendipity.
- **Small evaluation set:** 20-25 users and few held-out items per user make Precision/Recall noisy.
- **Hand-set weights:** interaction weights, decay half-life and title/tag repetition were not tuned.
- **No context:** time of day, device, article freshness and quality are ignored.

## Possible improvements

- Replace/augment TF-IDF with **word or sentence embeddings** (Word2Vec, GloVe, Sentence-BERT) to capture semantics.
- **Hybrid model:** add collaborative filtering (item-item or matrix factorization) once there is more interaction data.
- Add **MMR re-ranking** for diversity, and a freshness boost for new articles.
- Tune weights and half-life with cross-validation; add NDCG@5 and MAP to the metrics.
- Serve with **FastAPI**, cache article vectors, and use approximate nearest neighbours (FAISS) at scale.
