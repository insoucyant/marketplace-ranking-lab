import pandas as pd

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
query_activity['relevance_rank'] = (
    query_activity.groupby('query_id')['relevance_grade']
    .rank(method='first', ascending=False)
    .astype(int) # Optional: converts 1.0, 2.0 to clean integers 1, 2
)

print(query_activity)



