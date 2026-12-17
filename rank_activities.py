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
filt = query_activity["hb_rank"] <= 3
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
filt = query_activity["ideal_rank"] <= 3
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








