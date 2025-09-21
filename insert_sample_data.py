from pymongo import MongoClient

client = MongoClient("mongodb://localhost:27017")
db = client["fraudDB"]
collection = db["transactions"]

# Transactions ensuring overlap for combined fraud testing
sample_data = [
    # Both RF + Rule-based
    {"TransactionID": "T101", "CustomerID": "C101", "Name": "Alice", "Age": 30, "Address": "123 Maple Street",
     "Amount": 5000.0, "FraudIndicator": 1},
    {"TransactionID": "T102", "CustomerID": "C102", "Name": "Bob", "Age": 45, "Address": "456 Oak Avenue",
     "Amount": 7500.0, "FraudIndicator": 1},

    # Rule Only
    {"TransactionID": "T103", "CustomerID": "C103", "Name": "Charlie", "Age": 29, "Address": "789 Pine Road",
     "Amount": 2000.0, "FraudIndicator": 1},
    {"TransactionID": "T104", "CustomerID": "C104", "Name": "Diana", "Age": 38, "Address": "321 Cedar Lane",
     "Amount": 1800.0, "FraudIndicator": 1},

    # RF Only
    {"TransactionID": "T105", "CustomerID": "C105", "Name": "Ethan", "Age": 41, "Address": "654 Birch Boulevard",
     "Amount": 6000.0, "FraudIndicator": 1},
    {"TransactionID": "T106", "CustomerID": "C106", "Name": "Fiona", "Age": 34, "Address": "987 Elm Street",
     "Amount": 6200.0, "FraudIndicator": 1},

    # Non-fraudulent for other parts of dashboard
    {"TransactionID": "T107", "CustomerID": "C107", "Name": "George", "Age": 52, "Address": "159 Spruce Road",
     "Amount": 500.0, "FraudIndicator": 0},
    {"TransactionID": "T108", "CustomerID": "C108", "Name": "Hannah", "Age": 28, "Address": "753 Willow Avenue",
     "Amount": 800.0, "FraudIndicator": 0},
    {"TransactionID": "T109", "CustomerID": "C109", "Name": "Ian", "Age": 47, "Address": "246 Cherry Lane",
     "Amount": 400.0, "FraudIndicator": 0},
    {"TransactionID": "T110", "CustomerID": "C110", "Name": "Jane", "Age": 31, "Address": "135 Poplar Street",
     "Amount": 300.0, "FraudIndicator": 0}
]

collection.insert_many(sample_data)
print("Inserted sample transactions for combined fraud testing!")
