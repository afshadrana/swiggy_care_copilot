
import re
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Initialize the stemmer
stemmer = PorterStemmer()


def clean_text(s):
    """
    Basic cleaning:
    1. Convert to lowercase
    2. Remove URLs
    3. Remove user mentions
    4. Remove order references
    5. Remove hashtags
    6. Remove punctuation and digits
    7. Tokenize into words
    """

    text = str(s).lower()

    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # Remove user mentions
    text = re.sub(r"@\w+", " ", text)

    # Remove order references, e.g. order #ORD000123
    text = re.sub(r"\border\s*#?\s*ord\d+\b", " ", text)

    # Remove remaining order IDs
    text = re.sub(r"\bord\d+\b", " ", text)

    # Remove hashtags
    text = re.sub(r"#\w+", " ", text)

    # Remove punctuation and digits
    text = re.sub(r"[^a-z\s]", " ", text)

    # Tokenize
    tokens = re.findall(r"[a-z]+", text)

    return tokens


def preprocess(s):
    """
    Advanced preprocessing:
    1. Apply basic cleaning
    2. Remove English stop words
    3. Apply Porter stemming
    """

    tokens = clean_text(s)

    processed_tokens = [
        stemmer.stem(word)
        for word in tokens
        if word not in (ENGLISH_STOP_WORDS - {"not", "no", "never"})
    ]

    return " ".join(processed_tokens)


if __name__ == "__main__":

    examples = [
        "My refund is still pending!!!",
        "Order #ORD000123 has not arrived.",
        "Please help @support, my food is delayed.",
        "I received the wrong item https://help.example.com",
        "The payment was deducted but the order failed."
    ]

    import pandas as pd

    tickets_df = pd.read_csv("data/raw/tickets.csv")

    tickets_df["cleaned_tokens"] = tickets_df["ticket_text"].apply(clean_text)
    tickets_df["processed_text"] = tickets_df["ticket_text"].apply(preprocess)

    print("\nFULL DATASET VALIDATION")
    print("Total tickets:", len(tickets_df))

    # Check whether unwanted patterns remain
    cleaned_texts = tickets_df["cleaned_tokens"].apply(
        lambda tokens: " ".join(tokens)
    )

    print("URLs remaining:", cleaned_texts.str.contains(
        r"https?://|www\.", regex=True
    ).sum())

    print("Order IDs remaining:", cleaned_texts.str.contains(
        r"\bord\d+\b", regex=True
    ).sum())

    print("Digits remaining:", cleaned_texts.str.contains(
        r"\d", regex=True
    ).sum())

    print("Missing processed text:", tickets_df["processed_text"].isna().sum())

    print("\nSample cleaned tickets:")
    print(tickets_df[["ticket_text", "processed_text"]].head(10).to_string(index=False))

    print("BASIC CLEANING")
    for ticket in examples:
        print("Original:", ticket)
        print("Cleaned:", clean_text(ticket))
        print()

    print("\nADVANCED PREPROCESSING")
    for ticket in examples:
        print("Original:", ticket)
        print("Processed:", preprocess(ticket))
        print()

from collections import Counter
import math


def tfidf_manual(corpus, doc_index, term):
    """
    Calculate TF-IDF manually.

    corpus: List of preprocessed ticket strings
    doc_index: Index of the ticket to evaluate
    term: Word whose TF-IDF score is required
    """

    documents = [doc.split() for doc in corpus]

    # Term frequency in the selected document
    selected_doc = documents[doc_index]
    term_counts = Counter(selected_doc)

    total_words = len(selected_doc)

    if total_words == 0:
        return 0.0

    tf = term_counts[term] / total_words

    # Number of documents containing the term
    total_documents = len(documents)

    documents_with_term = sum(
        1 for doc in documents if term in doc
    )

    if documents_with_term == 0:
        return 0.0

    # Inverse document frequency
    idf = math.log(total_documents / documents_with_term)

    return tf * idf

# --------------------------------------------------
# Ticket classification using trained MiniLM + MLP
# --------------------------------------------------

import torch
import torch.nn as nn
from pathlib import Path
from sentence_transformers import SentenceTransformer


class TicketMLP(nn.Module):

    def __init__(self, input_size, num_classes):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


BASE_DIR = Path(__file__).resolve().parent.parent
TICKET_MODEL_PATH = BASE_DIR / "models" / "ticket_mlp_v1.pt"

_embedding_model = None
_ticket_model = None
_ticket_classes = None


def load_ticket_classifier():

    global _embedding_model, _ticket_model, _ticket_classes

    if _ticket_model is not None:
        return

    checkpoint = torch.load(
    TICKET_MODEL_PATH,
    map_location="cpu",
    weights_only=False
    )

    _ticket_classes = checkpoint["classes"]

    _embedding_model = SentenceTransformer(
        "all-MiniLM-L6-v2",
        device="cpu"
    )

    _ticket_model = TicketMLP(
        checkpoint["input_size"],
        checkpoint["num_classes"]
    )

    _ticket_model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    _ticket_model.eval()


def classify_ticket(text):

    load_ticket_classifier()

    cleaned_text = " ".join(clean_text(text))

    embedding = _embedding_model.encode(
        [cleaned_text],
        convert_to_numpy=True
    )

    input_tensor = torch.tensor(
        embedding,
        dtype=torch.float32
    )

    with torch.no_grad():

        logits = _ticket_model(input_tensor)

        probabilities = torch.softmax(logits, dim=1)

        confidence, predicted_index = torch.max(
            probabilities,
            dim=1
        )

    category = _ticket_classes[predicted_index.item()]

    return category, round(confidence.item(), 4)
