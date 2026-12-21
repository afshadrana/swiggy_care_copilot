
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import joblib

from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score
)

from src.text import clean_text


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "raw" / "tickets.csv"
MODEL_PATH = BASE_DIR / "models" / "ticket_mlp_v1.pt"

torch.manual_seed(42)
np.random.seed(42)
torch.set_num_threads(2)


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


def main():

    # 1. Load data
    df = pd.read_csv(DATA_PATH)

    # Light cleaning only: no stemming or stop-word removal
    texts = df["ticket_text"].apply(
        lambda x: " ".join(clean_text(x))
    ).tolist()

    encoder = LabelEncoder()
    y = encoder.fit_transform(df["category"])

    # 2. Generate MiniLM embeddings
    print("Loading MiniLM...")
    sentence_model = SentenceTransformer(
        "all-MiniLM-L6-v2",
        device="cpu"
    )

    print("Generating ticket embeddings...")
    embeddings = sentence_model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    print("Embedding shape:", embeddings.shape)
    assert embeddings.shape[1] == 384

    # 3. Same stratified split as Classifier 1
    indices = np.arange(len(y))

    train_idx, test_idx = train_test_split(
        indices,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    X_train = torch.tensor(
        embeddings[train_idx],
        dtype=torch.float32
    )
    X_test = torch.tensor(
        embeddings[test_idx],
        dtype=torch.float32
    )

    y_train = torch.tensor(
        y[train_idx],
        dtype=torch.long
    )
    y_test = torch.tensor(
        y[test_idx],
        dtype=torch.long
    )

    print("Training tickets:", len(X_train))
    print("Testing tickets:", len(X_test))

    # 4. Initialize neural network
    model = TicketMLP(
        input_size=384,
        num_classes=len(encoder.classes_)
    )

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
        weight_decay=0.0001
    )

    # 5. Train for 120 epochs
    print("\nTraining MiniLM + PyTorch MLP...")

    loss_history = []

    for epoch in range(120):

        model.train()

        # Clear gradients
        optimizer.zero_grad()

        # Forward pass
        outputs = model(X_train)

        # Calculate loss
        loss = criterion(outputs, y_train)

        # Backpropagation
        loss.backward()

        # Update weights
        optimizer.step()

        if (epoch + 1) % 10 == 0:
            loss_history.append({
                "epoch": epoch + 1,
                "training_loss": round(loss.item(), 6)
            })

    print("\nTRAINING LOSS")
    print(pd.DataFrame(loss_history).to_string(index=False))

    # 6. Evaluate
    model.eval()

    with torch.no_grad():
        test_outputs = model(X_test)
        predictions = torch.argmax(
            test_outputs,
            dim=1
        ).numpy()

    y_true = y_test.numpy()
    labels = np.arange(len(encoder.classes_))

    print("\nACCURACY:",
          round(accuracy_score(y_true, predictions), 4))

    print("MACRO F1:",
          round(f1_score(y_true, predictions, average="macro"), 4))

    print("\nCLASSIFICATION REPORT")
    print(classification_report(
        y_true,
        predictions,
        labels=labels,
        target_names=encoder.classes_,
        zero_division=0
    ))

    print("\nCONFUSION MATRIX")
    print("Class order:", list(encoder.classes_))
    print(confusion_matrix(
        y_true,
        predictions,
        labels=labels
    ))

    # 7. Save model and supporting information
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    torch.save({
        "model_state_dict": model.state_dict(),
        "input_size": 384,
        "num_classes": len(encoder.classes_),
        "classes": list(encoder.classes_),
        "embedding_model": "all-MiniLM-L6-v2",
        "hidden_layers": [128, 64],
        "dropout": 0.3,
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "epochs": 120,
        "loss_history": loss_history
    }, MODEL_PATH)

    print("\nModel saved:", MODEL_PATH)


if __name__ == "__main__":
    main()
