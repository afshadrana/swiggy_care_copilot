\# Part C — Ticket Text Classification



\## 1. Text Cleaning and Preprocessing



Implemented `clean\_text()` to:

\- Convert text to lowercase.

\- Remove URLs, user mentions, hashtags and order references.

\- Remove punctuation and digits.

\- Tokenize text into words.



Implemented `preprocess()` to:

\- Remove English stop words using Scikit-learn.

\- Apply Porter stemming using NLTK.



Validation results:



| Check | Result |

|---|---:|

| Total tickets | 900 |

| URLs remaining | 0 |

| Order IDs remaining | 0 |

| Digits remaining | 0 |

| Missing processed text | 0 |



The word "not" is retained because negation changes complaint meaning.



\## 2. Bag of Words and TF-IDF



| Metric | Bag of Words | TF-IDF |

|---|---:|---:|

| Vocabulary size | 173 | 173 |

| Matrix shape | 900 × 173 | 900 × 173 |

| Zero cells | 95.99% | 95.99% |



The matrices are sparse because each ticket uses only a small portion of the total vocabulary.



\## 3. Manual TF-IDF Calculation



Example ticket:



"I was promised a refund but nothing has come back to my account, very disappointed!!!"



Preprocessed text:



`promis refund come account disappoint`



For the term `refund`:



\- TF = 1 / 5 = 0.20

\- IDF = ln(900 / document\_frequency)

\- TF-IDF = TF × IDF = 0.3885



Manual calculation was verified against a matrix constructed using the same formula. Both returned 0.3885.



Five highest-scoring terms in the example ticket:



| Term | TF-IDF |

|---|---:|

| come | 0.7167 |

| promis | 0.5627 |

| account | 0.5225 |

| disappoint | 0.5079 |

| refund | 0.3885 |


## 4. Classifier 1 — TF-IDF + Logistic Regression

### Dataset split

- Training tickets: 720 (80%)
- Testing tickets: 180 (20%)
- Random state: 42
- Stratification: category
- Test support: 30 tickets per category

The TF-IDF vectorizer was fitted only on the training dataset to prevent data leakage.

### Performance

| Metric | Score |
|---|---:|
| Accuracy | 0.9500 |
| Macro-F1 | 0.9500 |

### Per-class performance

| Category | Precision | Recall | F1-score |
|---|---:|---:|---:|
| app_or_account | 0.90 | 0.93 | 0.92 |
| food_quality | 1.00 | 0.93 | 0.97 |
| late_delivery | 0.94 | 0.97 | 0.95 |
| payment_failure | 0.94 | 1.00 | 0.97 |
| refund_status | 1.00 | 0.90 | 0.95 |
| wrong_or_missing_item | 0.94 | 0.97 | 0.95 |
| **Macro average** | **0.95** | **0.95** | **0.95** |

### Confusion matrix

Class order:

1. app_or_account
2. food_quality
3. late_delivery
4. payment_failure
5. refund_status
6. wrong_or_missing_item

| Actual / Predicted | App | Food | Late | Payment | Refund | Wrong item |
|---|---:|---:|---:|---:|---:|---:|
| App | 28 | 0 | 1 | 1 | 0 | 0 |
| Food | 1 | 28 | 0 | 0 | 0 | 1 |
| Late | 1 | 0 | 29 | 0 | 0 | 0 |
| Payment | 0 | 0 | 0 | 30 | 0 | 0 |
| Refund | 1 | 0 | 0 | 1 | 27 | 1 |
| Wrong item | 0 | 0 | 1 | 0 | 0 | 29 |

### Interpretation

The TF-IDF Logistic Regression classifier achieved a macro-F1 score of 0.95, exceeding the assignment target of 0.85.

It correctly classified 171 out of 180 test tickets. Payment failure had perfect recall, while refund status had the most misclassifications.

The trained model was saved as `models/ticket_tfidf_v1.pkl`.

## 5. Ticket Class Distribution

The synthetic dataset contains 900 tickets distributed equally across six categories.

| Category | Number of tickets | Percentage |
|---|---:|---:|
| app_or_account | 150 | 16.67% |
| food_quality | 150 | 16.67% |
| late_delivery | 150 | 16.67% |
| payment_failure | 150 | 16.67% |
| refund_status | 150 | 16.67% |
| wrong_or_missing_item | 150 | 16.67% |
| **Total** | **900** | **100%** |

The dataset is balanced, with 150 tickets in each category. Therefore, no class required oversampling or undersampling.

## 6. Original Tickets and Text Preprocessing Examples

Five examples from the ticket dataset demonstrate the cleaning process.

| Original ticket | Cleaned text |
|---|---|
| I was promised a refund but nothing has come back to my account, very disappointed!!! | i was promised a refund but nothing has come back to my account very disappointed |
| GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT | got paneer instead of chicken wrong item delivered this is urgent |
| CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT | card was charged and the app says payment pending this is urgent |
| incomplete order delivered, the raita is absent https://help.example.com/t/6474 | incomplete order delivered the raita is absent |
| order delayed by almost an hour, nobody is updating me, thanks | order delayed by almost an hour nobody is updating me thanks |

### Stemming versus retaining original words

Porter stemming was selected instead of retaining all original word forms.

| Original word | Porter stem | Without stemming |
|---|---|---|
| delayed | delay | delayed |
| delivered | deliv | delivered |
| complaints | complaint | complaints |

Stemming reduces variations of related words and can help the classifier recognize similar complaint terminology. However, stemming can produce incomplete word fragments. The word "not" was deliberately retained because negation can change the meaning of a customer complaint.

## 7. Classifier 2 — MiniLM Embeddings + PyTorch MLP

### Embedding generation

The `all-MiniLM-L6-v2` sentence-transformer model was used to convert ticket text into numerical embeddings.

- Total tickets: 900
- Embedding dimensions: 384
- Embedding matrix: 900 × 384
- Device: CPU
- Text preparation: Basic cleaning only; no stemming or stop-word removal.

### Neural network architecture

The embeddings were passed to a Multi-Layer Perceptron (MLP).

| Layer | Configuration |
|---|---|
| Input | 384 features |
| Hidden layer 1 | Linear: 384 → 128 |
| Activation | ReLU |
| Regularization | Dropout: 0.3 |
| Hidden layer 2 | Linear: 128 → 64 |
| Activation | ReLU |
| Output | Linear: 64 → 6 classes |

### Training configuration

| Parameter | Value |
|---|---|
| Loss function | CrossEntropyLoss |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Epochs | 120 |
| Random state | 42 |
| Training samples | 720 |
| Testing samples | 180 |

Dropout and weight decay were used to reduce overfitting. CrossEntropyLoss was applied to raw model logits with integer-encoded category labels.

### Training loss history

| Epoch | Training loss |
|---:|---:|
| 10 | 1.7303 |
| 20 | 1.5794 |
| 30 | 1.2816 |
| 40 | 0.8804 |
| 50 | 0.5115 |
| 60 | 0.3011 |
| 70 | 0.1951 |
| 80 | 0.1451 |
| 90 | 0.1071 |
| 100 | 0.0962 |
| 110 | 0.0871 |
| 120 | 0.0598 |

Training loss decreased consistently throughout the 120 epochs.

### MiniLM test performance

| Metric | Score |
|---|---:|
| Accuracy | 0.9667 |
| Macro-F1 | 0.9668 |

### Per-class performance

| Category | Precision | Recall | F1-score |
|---|---:|---:|---:|
| app_or_account | 0.94 | 0.97 | 0.95 |
| food_quality | 1.00 | 0.97 | 0.98 |
| late_delivery | 1.00 | 0.97 | 0.98 |
| payment_failure | 0.97 | 1.00 | 0.98 |
| refund_status | 0.93 | 0.93 | 0.93 |
| wrong_or_missing_item | 0.97 | 0.97 | 0.97 |
| **Macro average** | **0.97** | **0.97** | **0.97** |

### Confusion matrix

Class order:

1. app_or_account
2. food_quality
3. late_delivery
4. payment_failure
5. refund_status
6. wrong_or_missing_item

| Actual / Predicted | App | Food | Late | Payment | Refund | Wrong item |
|---|---:|---:|---:|---:|---:|---:|
| App | 29 | 0 | 0 | 1 | 0 | 0 |
| Food | 0 | 29 | 0 | 0 | 1 | 0 |
| Late | 1 | 0 | 29 | 0 | 0 | 0 |
| Payment | 0 | 0 | 0 | 30 | 0 | 0 |
| Refund | 1 | 0 | 0 | 0 | 28 | 1 |
| Wrong item | 0 | 0 | 0 | 0 | 1 | 29 |

### Training versus testing performance

| Metric | Training | Testing |
|---|---:|---:|
| Accuracy | 0.9903 | 0.9667 |
| Macro-F1 | 0.9903 | 0.9668 |

Training performance is slightly higher than test performance, indicating a small generalization gap and some overfitting. However, the test macro-F1 remains strong at 0.9668.

The trained model weights were saved as `models/ticket_mlp_v1.pt`.

## 8. Misclassification and Error Analysis

The MiniLM classifier produced six incorrect predictions on the test dataset.

| Ticket ID | Actual category | Predicted category | Likely cause |
|---|---|---|---|
| T0596 | refund_status | wrong_or_missing_item | Contains both refund and wrong/missing item complaints. |
| T0273 | wrong_or_missing_item | refund_status | Missing food item and refund request appear together. |
| T0514 | refund_status | app_or_account | Refund issue combined with application crash. |
| T0646 | food_quality | refund_status | Food quality complaint combined with refund request. |
| T0091 | late_delivery | app_or_account | Delivery delay combined with application issue. |
| T0756 | app_or_account | payment_failure | Address update problem combined with wallet payment failure. |

### Error analysis observations

- Multiple complaints in one ticket create category ambiguity.
- Refund-related vocabulary can overlap with wrong-item and food-quality complaints.
- App and payment issues can occur together.
- The current classifier assigns one primary category, even when a ticket contains multiple issues.

A future improvement could use multi-label classification or a separate primary-versus-secondary complaint detection mechanism.

## 9. Classifier Comparison and Selection

| Metric | TF-IDF + Logistic Regression | MiniLM + MLP |
|---|---:|---:|
| Test accuracy | 0.9500 | 0.9667 |
| Test macro-F1 | 0.9500 | 0.9668 |
| Correct predictions | 171/180 | 174/180 |
| Incorrect predictions | 9 | 6 |

### Selected classifier: MiniLM + MLP

MiniLM + MLP was selected as the ticket-routing classifier because it achieved the higher test macro-F1 score and made fewer classification errors.

TF-IDF + Logistic Regression remains available as a lightweight baseline model.

The improvement is based on this particular synthetic dataset and test split; further validation on unseen real-world tickets would be required before production use.

## 10. Ticket Classification Function

Implemented `classify_ticket(text)` in `src/text.py`.

The function:

1. Cleans the incoming ticket text.
2. Generates a 384-dimensional MiniLM embedding.
3. Loads the trained PyTorch MLP model.
4. Predicts the ticket category.
5. Calculates the softmax confidence score.
6. Returns the predicted category and confidence.

### Test example

Input:

`my order has not arrived and it is late`

Output:

- Predicted category: `late_delivery`
- Confidence: `0.9933` (99.33%)

The function was successfully tested using the saved MiniLM model.

### Part C conclusion

Part C successfully implemented text cleaning, preprocessing, Bag of Words, TF-IDF, manual TF-IDF calculation, Logistic Regression classification, MiniLM embeddings, PyTorch neural network training, model evaluation, error analysis and a reusable ticket-classification function.

Both trained classifiers were saved for future integration into the Swiggy Care Copilot.


