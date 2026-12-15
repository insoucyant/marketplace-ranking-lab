import pandas as pd

print("*"*40)
# Rank by Relevance
query_activity = pd.read_csv("data/query_activity.csv", header=0)
#---------------------------------------------------------------------
df_gb = query_activity.groupby('query_id')['relevance_grade']
filt = df_gb.rank(method='dense', ascending=False)==1
df_rg = query_activity.loc[filt].copy()
cols = ["query_id", "relevance_grade","activity_id"]
# Calculate Precision@1
df_rg["precision_1"] = (df_rg["relevance_grade"] > 0).astype(int)
cols = cols + ['precision_1']
print (df_rg[cols])
print("*"*40)
# compare the activity with the highest manual relevance grade against the activity ranked first by historical bookings for each query
df_gb = query_activity.groupby('query_id')['historical_bookings'] # gb --> Group By
filt = df_gb.rank(method='dense', ascending=False) == 1
df_hb = query_activity.loc[filt].copy() # hb --> Historical Bookings
cols  = ["query_id", "relevance_grade","activity_id","historical_bookings"]
# Calculate Precision@1
df_hb["precision_1"] = (df_hb["relevance_grade"] > 0).astype(int)
cols = cols +  ['precision_1']
print(df_hb[cols])
print("*"*40)
print("Mean Precision@1, relevance order", df_rg["precision_1"].mean())
print("Mean Precision@1, popularity order", df_hb["precision_1"].mean())



