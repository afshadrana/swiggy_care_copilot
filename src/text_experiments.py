import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from src.text import preprocess, tfidf_manual

# Load ticket dataset
df = pd.read_csv("data/raw/tickets.csv")

# Apply preprocessing
df["processed_text"] = df["ticket_text"].apply(preprocess)

corpus = df["processed_text"].tolist()

# 1. Bag of Words
bow_vectorizer = CountVectorizer()
bow_matrix = bow_vectorizer.fit_transform(corpus)

# 2. TF-IDF
tfidf_vectorizer = TfidfVectorizer()
tfidf_matrix = tfidf_vectorizer.fit_transform(corpus)

# Calculate percentage of zero cells
def sparsity_percentage(matrix):
    total_cells = matrix.shape[0] * matrix.shape[1]
    zero_cells = total_cells - matrix.nnz
    return (zero_cells / total_cells) * 100

print("\nBAG OF WORDS")
print("Vocabulary size:", len(bow_vectorizer.vocabulary_))
print("Matrix shape:", bow_matrix.shape)
print("Zero cells (%):", round(sparsity_percentage(bow_matrix), 2))

print("\nTF-IDF")
print("Vocabulary size:", len(tfidf_vectorizer.vocabulary_))
print("Matrix shape:", tfidf_matrix.shape)
print("Zero cells (%):", round(sparsity_percentage(tfidf_matrix), 2))

# Manual TF-IDF demonstration using the first ticket
doc_index = 0
term = "refund"

manual_score = tfidf_manual(corpus, doc_index, term)

print("\nMANUAL TF-IDF")
print("Ticket:", df.loc[doc_index, "ticket_text"])
print("Processed ticket:", corpus[doc_index])
print("Term:", term)
print("Manual TF-IDF score:", round(manual_score, 4))

# Compare against Scikit-learn
term_index = tfidf_vectorizer.vocabulary_.get(term)

if term_index is not None:
    sklearn_score = tfidf_matrix[doc_index, term_index]
    print("Scikit-learn TF-IDF score:", round(float(sklearn_score), 4))


# Compare using the exact assignment TF-IDF formula

# Document frequency for each word
document_frequency = np.asarray(
    (bow_matrix > 0).sum(axis=0)
).ravel()

# IDF = log(total documents / documents containing term)
manual_idf = np.log(len(corpus) / document_frequency)

# TF = term count / total words in each document
row_totals = np.asarray(bow_matrix.sum(axis=1)).ravel()

normalized_counts = bow_matrix.astype(float).multiply(
    (1 / row_totals)[:, None]
)

# Exact TF-IDF matrix using assignment formula
exact_tfidf_matrix = normalized_counts.multiply(manual_idf).tocsr()

# Compare manual calculation with exact matrix
term_index = bow_vectorizer.vocabulary_["refund"]

exact_score = exact_tfidf_matrix[doc_index, term_index]

print("\nEXACT FORMULA COMPARISON")
print("Manual TF-IDF:", round(manual_score, 4))
print("Matrix TF-IDF:", round(float(exact_score), 4))

# Five highest-scoring terms in the first ticket
first_ticket_scores = exact_tfidf_matrix[doc_index].toarray().ravel()

feature_names = bow_vectorizer.get_feature_names_out()

top_indices = first_ticket_scores.argsort()[::-1][:5]

print("\nTOP FIVE TF-IDF TERMS IN FIRST TICKET")

for index in top_indices:
    print(
        feature_names[index],
        round(first_ticket_scores[index], 4)
    )

