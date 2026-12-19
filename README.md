# Banking Customer Support Intent Classifier

Fine-tuned `distilbert-base-uncased` on a refined 5-class banking support dataset to accurately route urgent customer queries.

## Links
- **Kaggle Dataset:** [Link to your Kaggle Dataset]
- **Hugging Face Model:** [Link to your Hugging Face Model]

## Project Structure
- `prepare_data.py`: Cleans, filters, deduplicates, and splits the raw dataset.
- `train.py`: Fine-tunes DistilBERT, evaluates on the test split, and pushes weights to Hugging Face.
- `inference.py`: Runs sample predictions using the hosted Hugging Face model.

## Quickstart
```bash
pip install -r requirements.txt
python inference.py
```
