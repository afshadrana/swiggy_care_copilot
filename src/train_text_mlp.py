
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

from src.text import clean_text


# --------------------------------------------------
# 1. Reproducibility
# --------------------------------------------------

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "raw" / "tickets.csv"
MODEL_PATH = BASE_DIR / "models" / "ticket_mlp_v1.pt"

DEVICE = torch.device("cpu")


# --------------------------------------------------
# 2. Neural network architecture
# --------------------------------------------------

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


# --------------------------------------------------
# 3. Load ticket data
# --------------------------------------------------

def main():

    df = pd.read_csv(DATA_PATH)

    # Light cleaning only: no stemming or stop-word removal
    cleaned_tickets = df["ticket_text"].apply(
        lambda text: " ".join(clean_text(text))
    ).tolist()

    labels = df["category"].tolist()

    encoder = LabelEncoder()
    y = encoder.fit_transform(labels)

    print("Total tickets:", len(df))
    print("Categories:", list(encoder.classes_))


    # --------------------------------------------------
    # 4. Generate MiniLM embeddings
    # --------------------------------------------------

    print("\nLoading MiniLM...")

    embedding_model = SentenceTransformer(
        "all-MiniLM-L6-v2",
        device="cpu"
    )

    print("Generating ticket embeddings...")

    embeddings = embedding_model.encode(
        cleaned_tickets,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    print("Embedding shape:", embeddings.shape)

    assert embeddings.shape == (900, 384)


    # --------------------------------------------------
    # 5. Train-test split
    # --------------------------------------------------

    indices = np.arange(len(y))

    train_indices, test_indices = train_test_split(
        indices,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    X_train = embeddings[train_indices]
    X_test = embeddings[test_indices]

    y_train = y[train_indices]
    y_test = y[test_indices]

    print("\nTraining tickets:", len(X_train))
    print("Testing tickets:", len(X_test))


    # --------------------------------------------------
    # 6. Convert to PyTorch tensors
    # --------------------------------------------------

    X_train_tensor = torch.tensor(
        X_train,
        dtype=torch.float32
    ).to(DEVICE)

    X_test_tensor = torch.tensor(
        X_test,
        dtype=torch.float32
    ).to(DEVICE)

    y_train_tensor = torch.tensor(
        y_train,
        dtype=torch.long
    ).to(DEVICE)


    # --------------------------------------------------
    # 7. Initialize model and optimizer
    # --------------------------------------------------

    model = TicketMLP(
        input_size=384,
        num_classes=len(encoder.classes_)
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
        weight_decay=0.0001
    )

    EPOCHS = 120

    loss_history = []


    # --------------------------------------------------
    # 8. Training loop
    # --------------------------------------------------

    print("\nTraining MiniLM + PyTorch MLP...")

    for epoch in range(EPOCHS):

        model.train()

        # Step 1: Clear previous gradients
        optimizer.zero_grad()

        # Step 2: Forward pass
        outputs = model(X_train_tensor)

        # Step 3: Calculate loss
        loss = criterion(outputs, y_train_tensor)

        # Step 4: Backpropagation
        loss.backward()

        # Step 5: Update weights
        optimizer.step()

        if (epoch + 1) % 10 == 0:

            loss_value = loss.item()
            loss_history.append((epoch + 1, loss_value))

            print(
                f"Epoch {epoch + 1}/{EPOCHS} "
                f"- Loss: {loss_value:.4f}"
            )


    # --------------------------------------------------
    # 9. Evaluation
    # --------------------------------------------------

    model.eval()

    with torch.no_grad():

        test_outputs = model(X_test_tensor)

        predictions = torch.argmax(
            test_outputs,
            dim=1
        ).cpu().numpy()

    # Training-set performance for overfitting analysis
    with torch.no_grad():
        train_outputs = model(X_train_tensor)

        train_predictions = torch.argmax(
            train_outputs,
            dim=1
        ).cpu().numpy()

    print("\nTRAINING VS TEST PERFORMANCE")

    print(
        "Training accuracy:",
        round(accuracy_score(y_train, train_predictions), 4)
    )

    print(
        "Training macro-F1:",
        round(f1_score(y_train, train_predictions, average="macro"), 4)
    )

    print(
        "Test accuracy:",
        round(accuracy_score(y_test, predictions), 4)
    )

    print(
        "Test macro-F1:",
        round(f1_score(y_test, predictions, average="macro"), 4)
    )

    # Show every incorrectly classified test ticket
    error_df = df.iloc[test_indices].copy()

    error_df["actual_category"] = encoder.inverse_transform(y_test)
    error_df["predicted_category"] = encoder.inverse_transform(predictions)

    errors = error_df[
        error_df["actual_category"] != error_df["predicted_category"]
    ]

    print("\nMISCLASSIFIED MINILM TEST TICKETS")
    print("Total errors:", len(errors))

    for _, row in errors.iterrows():
        print("\nTicket ID:", row["ticket_id"])
        print("Ticket:", row["ticket_text"])
        print("Actual:", row["actual_category"])
        print("Predicted:", row["predicted_category"])


    labels_order = np.arange(len(encoder.classes_))

    print("\nMINILM + PYTORCH RESULTS")

    print(
        "Accuracy:",
        round(accuracy_score(y_test, predictions), 4)
    )

    print(
        "Macro F1:",
        round(
            f1_score(
                y_test,
                predictions,
                average="macro"
            ),
            4
        )
    )

    print("\nCLASSIFICATION REPORT")

    print(
        classification_report(
            y_test,
            predictions,
            labels=labels_order,
            target_names=encoder.classes_,
            zero_division=0
        )
    )

    print("\nCONFUSION MATRIX")
    print("Class order:", list(encoder.classes_))

    print(
        confusion_matrix(
            y_test,
            predictions,
            labels=labels_order
        )
    )


    # --------------------------------------------------
    # 10. Save model
    # --------------------------------------------------

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_size": 384,
            "num_classes": len(encoder.classes_),
            "classes": list(encoder.classes_),
            "seed": SEED,
            "epochs": EPOCHS
        },
        MODEL_PATH
    )

    print("\nModel saved:", MODEL_PATH)

    print("\nTraining loss history:")

    for epoch, loss_value in loss_history:
        print(f"Epoch {epoch}: {loss_value:.4f}")


if __name__ == "__main__":
    main()
