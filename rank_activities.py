import pandas as pd

query_activity = pd.read_csv("data/query_activity.csv", header=0)
df_rg = query_activity[query_activity.groupby('query_id')['relevance_grade'].rank(method='dense', ascending=False)==1]
print (df_rg[["query_id", "relevance_grade","activity_id"]])
df_gb = query_activity.groupby('query_id')['historical_bookings']
filt = df_gb.rank(method='dense', ascending=False) == 1
df_hb = query_activity[filt]
cols  = ["query_id", "relevance_grade","activity_id","historical_bookings"]
print(df_hb[cols])
