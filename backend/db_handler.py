from pymongo import MongoClient
import pandas as pd

def get_db_connection(uri=None):
    if not uri:
        uri = "mongodb://localhost:27017"
    client = MongoClient(uri, serverSelectionTimeoutMS=5000)
    client.admin.command('ping')
    return client["fraudDB"]

def save_results_to_db(db, collection_name, df):
    if df.empty:
        return
    db[collection_name].delete_many({})
    db[collection_name].insert_many(df.to_dict("records"))

def fetch_collection_as_df(db, collection_name):
    data = list(db[collection_name].find({}, {"_id": 0}))
    return pd.DataFrame(data)
