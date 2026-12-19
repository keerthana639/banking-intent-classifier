from transformers import pipeline

REPO_NAME = "YOUR_HF_USERNAME/distilbert-banking-intents"  # <-- CHANGE THIS

classifier = pipeline("text-classification", model=REPO_NAME)

sample_queries = [
    "Why was my card declined at the grocery store?",
    "I lost my debit card on the train today, please freeze it.",
    "I sent money to my friend yesterday and it still hasn't arrived."
]

for query in sample_queries:
    result = classifier(query)[0]
    print(f"Query: {query}\n -> Predicted: {result['label']} (Confidence: {result['score']:.4f})\n")
