import numpy as np
import pandas as pd

def add_text_scores(df):
    data = df.copy()

    # Step 1: Lowercase and extract distinct words as sets

    query_word = data["query"].str.lower().str.split().apply(set)
    activity_word = data["activity"].str.lower().str.split().apply(set)

    # Step 2: Count shared distinct words
    data["word_overlap_score"] = [
        len(q & a) for q, a in zip(query_word, activity_word)
    ]  

    # Step 3: Count union of ditsinct words
    data["word_union_count"] = [
        len(q | a) for q, a in zip(query_word, activity_word)
    ]

    # Step 4: Calculate Jaccard Score
    data["jaccard_score"] = (
        data["word_overlap_score"] / data["word_union_count"]
    ).fillna(0)

    return data


def evaluate_ranking(df, score_cols, k=2):
    # Allow passing either a single column name (str) or a list of columns (for tie-breaking)
    if isinstance(score_cols, str):
        score_cols = [score_cols]

    data = df.copy()
    total_queries = data["query_id"].nunique()

    # 1. Sort by query_id (asc) and all_score_cols (desc), then assign rank 1, 2, 3, ...
    data = data.sort_values(
        by=["query_id"] + score_cols,
        ascending = [True] + [False] * len(score_cols),
        kind="mergesort" # Preserve original CSV order if ALL score_cols are still tied
    )

    data["rank"] = data.groupby("query_id").cumcount() + 1
    data["is_relevant"] = (data["relevance_grade"] > 0).astype(int)

    # 2. Precision@K
    topk = data[data["rank"] <= k].copy()
    precision_at_k = (
        topk.groupby("query_id")["is_relevant"].sum() / k
    ).sum() / total_queries

    # 3. MRR (evaluated across all ranks)
    relevant_rows = data[data["is_relevant"] == 1].copy()
    first_relevant_rank = relevant_rows.groupby("query_id")["rank"].min()
    mrr = (1 / first_relevant_rank).sum() / total_queries

    # 4. nDCG@k

    topk["dg"] = topk["relevance_grade"] / (
        np.log2(topk["rank"] + 1) 
        )
    dcg = topk.groupby("query_id")["dg"].sum()

    data["ideal_rank"] = (
        data.groupby("query_id")["relevance_grade"]
        .rank(method="first", ascending=False)
        .astype(int)
    )

    topk_ideal = data[data["ideal_rank"] <= k].copy()

    topk_ideal["idg"] = topk_ideal["relevance_grade"] / (
        np.log2(topk_ideal["ideal_rank"] + 1)
        )
    idcg = topk_ideal.groupby("query_id")["idg"].sum()

    ndcg_at_k = (dcg / idcg).fillna(0).sum() / total_queries

    return {
        "Ranking Column": " -> ".join(score_cols),
        f"Precision@{k}": round(precision_at_k, 4),
        "MRR": round(mrr, 4),
        f"nDCG@{k}": round(ndcg_at_k, 4) 
    }

# Execution
query_activity = pd.read_csv("data/query_activity.csv", header=0)
query_activity = add_text_scores(query_activity)

comparison = pd.DataFrame([
    evaluate_ranking(query_activity, "historical_bookings", k=2),
    evaluate_ranking(query_activity, "word_overlap_score", k=2),
    evaluate_ranking(query_activity, "jaccard_score", k=2),
    evaluate_ranking(query_activity, ["word_overlap_score", "historical_bookings"], k=2),
    evaluate_ranking(query_activity, ["jaccard_score", "historical_bookings"], k=2),
])

print(comparison)
