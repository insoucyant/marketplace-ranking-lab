import pandas as pd
import numpy as np

print("*"*40)
# Rank by Relevance (Top 2)
query_activity = pd.read_csv("data/query_activity.csv", header=0)
#---------------------------------------------------------------------
df_gb = query_activity.groupby('query_id')['relevance_grade']
# filt = df_gb.rank(method='dense', ascending=False)==1
filt = df_gb.rank(method='first', ascending=False) <= 2
df_rg = query_activity.loc[filt].copy()
# cols = ["query_id", "relevance_grade","activity_id"]
# Calculate Precision@1
# df_rg["precision_1"] = (df_rg["relevance_grade"] > 0).astype(int)
# cols = cols + ['precision_1']

df_rg["is_relevant"] = (df_rg["relevance_grade"] > 0).astype(int)
cols = ["query_id", "relevance_grade","activity_id"] + ["is_relevant"]
print("\n Relevance Grade:")
print (df_rg[cols])
print("*"*40)
# Per-query Precision@2 (relevance Order)
df_p2_rg = df_rg.groupby('query_id')['is_relevant'].mean()
print("\nPer query precision@2 (relevance):")
print(df_p2_rg)
print("*"*40)
# 2. Rank by Historical Bookings /Popularity (Top 2)
# compare the activity with the highest manual relevance grade against the activity ranked first by historical bookings for each query
df_gb = query_activity.groupby('query_id')['historical_bookings'] # gb --> Group By
# filt = df_gb.rank(method='dense', ascending=False) == 1
filt = df_gb.rank(method='first', ascending=False) <= 2
df_hb = query_activity.loc[filt].copy() # hb --> Historical Bookings
df_hb["is_relevant"] = (df_hb["relevance_grade"] > 0).astype(int)
cols = ["query_id", "relevance_grade", "activity_id", "historical_bookings", "is_relevant"]
print(df_hb[cols])
print("*"*40)
# Per Query Precision@2 (Popularity Order)
df_p2_hb = df_hb.groupby('query_id')['is_relevant'].mean()
print("\nPer-query precicison@2 (Popularity):")
print(df_p2_hb)
print("*"*40)

print("Mean Precision@2, relevance order", df_p2_rg.mean())
print("Mean Precision@2, popularity order", df_p2_hb.mean())

# MRR
# Save the rank (1, 2, 3, ...) per query based on relevance_grade
query_activity['relevance_rank'] = (
    query_activity.groupby('query_id')['relevance_grade']
    .rank(method='first', ascending=False)
    .astype(int) # Optional: converts 1.0, 2.0 to clean integers 1, 2
)
print("8"*80)
# 1. Save the rank (1, 2, 3, ...) per query based on historical bookings
print("Save the rank (1, 2, 3, ...) per query based on historical bookings")
query_activity['hb_rank'] = (
    query_activity.groupby('query_id')['historical_bookings']
    .rank(method='first', ascending=False)
    .astype(int)
)
cols = ["query_id", "activity_id", "relevance_grade", "historical_bookings", "relevance_rank", "hb_rank"]
print(query_activity[cols])
print("Filter to only relevant items (relevance_grade > 0)")
# 2. Filter to only relevant items (relevance_grade > 0)
filt = query_activity["relevance_grade"] > 0       
relevant_rows = query_activity.loc[filt]
print("Get the rank of first relevant item for each query")
# 3. Get the rank of first relevant item for each query
first_relevant_rank = relevant_rows.groupby('query_id')['hb_rank'].min()
print(first_relevant_rank)
print("Calculate Reciprocal Rank for queries that had at least one relevant item")
# 3. Calculate Reciprocal Rank for queries that had at least one relevant item
reciprocal_ranks = 1 / first_relevant_rank
print("Reciprocal Ranks (non-zero queries):")
print(reciprocal_ranks)
# 4. Sum all Reicporcal Ranks and divide by the TOTAL number of unique qeries (including q4!)
mrr = (reciprocal_ranks.sum()) / (query_activity["query_id"].nunique())
print(f"\nMRR: {mrr}")


# nDCG@k
k = 3
query_activity = pd.read_csv("data/query_activity.csv", header=0)
# Rank based on historical_bookings.
query_activity["hb_rank"] = (
    query_activity.groupby("query_id")["historical_bookings"]
    .rank(method="first", ascending=False)
    .astype(int)
    )

# Filter to top k for @k
filt = query_activity["hb_rank"] <= k
topk_hb = query_activity.loc[filt].copy()
print(topk_hb)
# Step 1: Cumularive Gain (CG@k) per query
cg_per_query = topk_hb.groupby("query_id")["relevance_grade"].sum()
print("CG@k per query")
print(cg_per_query)

# Step 2.1 Calculate row level discounted gain
topk_hb["discounted_gain"] = topk_hb["relevance_grade"]/np.log2(topk_hb["hb_rank"]+1)

# Step 2.2 Sum discounted gain per query to get DCG@k
dcg_per_query = topk_hb.groupby("query_id")["discounted_gain"].sum()
print("*"*10 + "DCG@k per Query" + "*"*10)
print(dcg_per_query)

# Step 3: Code for IDCG@k
# Step 3.1 Rank based on relevance_grade
query_activity["ideal_rank"] = (
    query_activity.groupby("query_id")["relevance_grade"]
    .rank(method="first", ascending=False)
    .astype(int)
)

# Step 3.2: Filter to top k ideal items
filt = query_activity["ideal_rank"] <= k
topk_ideal = query_activity.loc[filt].copy()

# Step 3.3: Calculate Row level Ideal Discounted Gain
topk_ideal["ideal_discounted_gain"] = topk_ideal["relevance_grade"]/(np.log2(topk_ideal["ideal_rank"]+1))

# Step 3.4: Sum Per Query to get IDCG@k
idcg_per_query = (
    topk_ideal.groupby("query_id")["ideal_discounted_gain"]
    .sum()
)

print("*" * 10 + " IDCG@k per Query " + "*" * 10)
print(idcg_per_query)

# Step 4.1: nDCG@k per query (fillna(0) handles q4 where 0/0 =NaN)
ndcg_per_query = (dcg_per_query/idcg_per_query).fillna(0)
print("*" * 10 + " nDCG@k per query " + "*" * 10)
print(ndcg_per_query)

# Step 4.2 Overall Mean nDCG@k
mean_ndcg = ndcg_per_query.mean()
print(f"\nOverall Mean nDCG@{k}: {mean_ndcg:.4f}")

# Start Afresh: Reusable Evaluation Function
query_activity = pd.read_csv("data/query_activity.csv", header=0)
def evaluate_ranking(df, score_col, k=3):
    data = df.copy()
    total_queries = data["query_id"].nunique()

    # 1. Rank items per query by the chosen ranking column
    data["rank"] = (
        data.groupby("query_id")[score_col]
        .rank(method="first", ascending=False)
        .astype(int)
    )
    data["is_relevant"] = (data["relevance_grade"] > 0).astype(int)

    # 2. Precision @ k
    filtk = (data["rank"] <= k)
    topk =  data.loc[filtk].copy()
    precision_at_k = (
        topk.groupby("query_id")["is_relevant"].sum()/k
    ).sum() / total_queries

    # 3. MRR (across all Ranks)
    relevant_filt = (data["is_relevant"] == 1)
    relevant_rows = data.loc[relevant_filt].copy()
    first_rel_rank = relevant_rows.groupby("query_id")["rank"].min()
    mrr = (
        ((1 / first_rel_rank).sum()) / total_queries
    )

    # 4. nDCG@k
    topk["dg"] = topk["relevance_grade"] / np.log2(topk["rank"] + 1)
    dcg = topk.groupby("query_id")["dg"].sum()

    data["ideal_rank"] = (
        data.groupby("query_id")["relevance_grade"]
        .rank(method="first", ascending=False)
        .astype(int)
    )
    filt_ideal = (data["ideal_rank"] <= k)
    topk_ideal = data.loc[filt_ideal].copy()
    topk_ideal["idg"] = topk_ideal["relevance_grade"] / np.log2(topk_ideal["ideal_rank"] + 1)
    idcg = topk_ideal.groupby("query_id")["idg"].sum()

    ndcg_at_k = (dcg / idcg).fillna(0).sum() / total_queries

    return {
        "Ranking Column": score_col,
        f"Precision@{k}": round(precision_at_k, 4),
        "MRR": round(mrr, 4),
        f"nDCG@{k}": round(ndcg_at_k, 4),
    }

# Compare Ideal vs. Popularity (Historical Bookings)
print("Results with k = 3")
results_at_3 = pd.DataFrame([
    evaluate_ranking(query_activity, "relevance_grade", k=3),
    evaluate_ranking(query_activity, "historical_bookings", k=3),
])
print(results_at_3)
print("Results with k = 2")
results_at_2 = pd.DataFrame([
    evaluate_ranking(query_activity, "relevance_grade", k=2),
    evaluate_ranking(query_activity, "historical_bookings", k=2),
])
print(results_at_2)
print("*"*40)
# Query Aware Ranking Baseline
query_activity = pd.read_csv("data/query_activity.csv", header=0)
query_activity["query_words"] = query_activity["query"].str.lower().str.split().apply(set)
query_activity["activity_words"] = query_activity["activity"].str.lower().str.split().apply(set)

print(query_activity[["query", "query_words", "activity", "activity_words"]])

print("*"*40)
# Find the common words
query_activity["common_words"] = [
    q & a for q, a in zip(query_activity["query_words"], query_activity["activity_words"])
]
# Count how many distinct words they share
query_activity["word_overlap_score"] = query_activity["common_words"].apply(len)
# Another way to write the above line:
query_activity["common_words"] = [
    q.intersection(a) for q, a in zip(query_activity["query_words"], query_activity["activity_words"])
]
print(query_activity[["query", "activity", "common_words", "word_overlap_score"]])

# Converting the above to a function
def add_word_overlap_score(df):
    data = df.copy()

    # Step 1: Lowercase and extract distinct words as sets.
    query_word = data["query"].str.lower().str.split().apply(set)
    activity_word = data["activity"].str.lower().str.split().apply(set)

    # Step 2: Count shared distinct words 
    data["word_overlap_score"] = [
        len(q & a) for q, a in zip(query_word, activity_word)
    ]

    # Step 3: Count unique distinct words
    data["word_length_score"] = [
        len(q | a) for q, a in zip(query_word, activity_word)
    ]

    # Step 4: Calculate Jaccard Score
    data["jaccard_score"] = (data["word_overlap_score"]/data["word_length_score"]).fillna(0)

    return data

query_activity = pd.read_csv("data/query_activity.csv", header=0)
query_activity = add_word_overlap_score(query_activity)

# # Compare Word Overlap vs. Popularity (Historical Bookings) at k=2
comparison = pd.DataFrame([
    evaluate_ranking(query_activity, "word_overlap_score", k=2),
    evaluate_ranking(query_activity, "historical_bookings", k=2),
])
print(comparison)

# Evaluate Ranking by multi column tie breaking 
def evaluate_ranking(df, score_cols, k=2):
    # Allow passing either a single column name (str) or a list of of columns (for tie-breaking)
    if isinstance(score_cols, str):
        score_cols = [score_cols]

    data = df.copy()
    total_queries = data["query_id"].nunique()

    # 1. Sort by query_id (asc) and all score_cols (desc), then assign rank 1, 2, 3...
    data = data.sort_values(
        by = ["query_id"] + score_cols,
        ascending=[True] + [False] * len(score_cols),
        kind="mergesort" # Preserve original CSV order if ALL score_cols are still tied
    )
    data["rank"] = data.groupby("query_id").cumcount() + 1
    data["is_relevant"] = (data["relevance_grade"] > 0).astype(int)

    # 2. Precision@k

    topk = data[data["rank"] <= k].copy()
    precision_at_k = (
        topk.groupby("query_id")["is_relevant"].sum() / k
    ).sum() / total_queries

    # 3. MRR (evaluated across all ranks)
    relevant_rows = data[data["is_relevant"] == 1]
    first_relevant_rank = relevant_rows.groupby("query_id")["rank"].min()
    mrr = (1/first_relevant_rank).sum() / total_queries

    # 4. nDCG@k
    topk["dg"] = topk["relevance_grade"] / np.log2(topk["rank"] + 1)
    dcg = topk.groupby("query_id")["dg"].sum()

    data["ideal_rank"] = (
        data.groupby("query_id")["relevance_grade"]
        .rank(method="first", ascending=False)
        .astype(int)
    )

    topk_ideal = data[data["ideal_rank"] <= k].copy()
    topk_ideal["idg"] = topk_ideal["relevance_grade"]/(np.log2(topk_ideal["ideal_rank"] + 1))
    idcg = topk_ideal.groupby("query_id")["idg"].sum()

    ndcg_at_k = (dcg / idcg).fillna(0).sum() / total_queries

    return {
        "Ranking Column": " -> ".join(score_cols),
        f"Precision@{k}": round(precision_at_k, 4),
        "MRR": round(mrr, 4),
        f"nDCG@{k}": round(ndcg_at_k, 4),
    }


# Compare all three approaches side by side
comparison = pd.DataFrame([
    evaluate_ranking(query_activity, "historical_bookings", k=2),
    evaluate_ranking(query_activity, "word_overlap_score", k=2),
    evaluate_ranking(query_activity, "jaccard_score", k=2),
    evaluate_ranking(query_activity, ["word_overlap_score", "historical_bookings"], k=2),
])
print(comparison)












