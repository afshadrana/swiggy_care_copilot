import json
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from itertools import combinations
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import re
from pathlib import Path
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

POLICY_PATH = Path("data/raw/policies.md")


def load_policy_text():
    """Read the original care policy handbook."""
    return POLICY_PATH.read_text(encoding="utf-8")


def section_chunker(text):
    """
    Create one chunk per policy section.
    Each chunk retains its policy ID.
    """
    matches = list(
        re.finditer(
            r"(?m)^##\s+(P\d{2})\s+-\s+(.+)$",
            text
        )
    )

    chunks = []

    for i, match in enumerate(matches):
        start = match.start()

        if i + 1 < len(matches):
            end = matches[i + 1].start()
        else:
            end = len(text)

        policy_id = match.group(1)
        section_text = text[start:end].strip()

        chunks.append({
            "chunk_id": policy_id,
            "policy_id": policy_id,
            "text": section_text
        })

    return chunks


def fixed_size_chunker(text, chunk_size=200):
    """
    Split the complete handbook into consecutive
    character-based chunks.
    """
    chunks = []

    for start in range(0, len(text), chunk_size):
        end = min(start + chunk_size, len(text))

        chunks.append({
            "chunk_id": f"fixed_{len(chunks):03d}",
            "policy_id": None,
            "start": start,
            "end": end,
            "text": text[start:end]
        })

    return chunks

def create_embeddings(chunks, model):
    """Convert chunk text into 384-dimensional embeddings."""
    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=False
    )

    assert embeddings.shape[1] == 384

    return embeddings


def cosine_sim(a, b):
    """Calculate cosine similarity using dot product and magnitudes."""
    a = np.asarray(a)
    b = np.asarray(b)

    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        return 0.0

    return float(np.dot(a, b) / denominator)


def verify_cosine_similarity(embeddings):
    """Compare our cosine function with sklearn on 20 vector pairs."""
    pairs = list(combinations(range(len(embeddings)), 2))

    differences = []

    for i, j in pairs[:20]:
        own_score = cosine_sim(embeddings[i], embeddings[j])

        sklearn_score = cosine_similarity(
            embeddings[i].reshape(1, -1),
            embeddings[j].reshape(1, -1)
        )[0][0]

        differences.append(abs(own_score - sklearn_score))

    largest_difference = max(differences)

    print("\nCOSINE SIMILARITY VALIDATION")
    print("Vector pairs tested:", len(differences))
    print("Largest absolute difference:", largest_difference)

    assert largest_difference < 1e-6

    print("Validation passed!")


def save_policy_store(chunks, embeddings):
    print("\nRETRIEVAL TEST")

    test_query = "My UPI payment was deducted but my order was not placed"

    results = retrieve(test_query, k=3)

    for result in results:
        print("\nPolicy:", result["policy_id"])
        print("Similarity:", round(result["score"], 4))
        print("Text:", result["text"][:200])
    """Save policy chunks and their vectors to a JSON file."""

    store = []

    for chunk, embedding in zip(chunks, embeddings):
        store.append({
            "chunk_id": chunk["chunk_id"],
            "policy_id": chunk["policy_id"],
            "text": chunk["text"],
            "embedding": embedding.tolist()
        })

    output_path = Path("data/processed/policy_store.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(store, file, indent=2)

    print("\nPOLICY STORE SAVED")
    print("File:", output_path)
    print("Number of policy entries:", len(store))


def load_policy_store():
    """Load saved policy chunks and embeddings."""

    store_path = Path("data/processed/policy_store.json")

    with store_path.open("r", encoding="utf-8") as file:
        store = json.load(file)

    return store


def retrieve(query, k=3, store=None):
    """Retrieve the top-k most relevant policy sections."""

    if store is None:
        store = load_policy_store()

    # Convert customer question into an embedding
    query_embedding = embedding_model.encode(
        query,
        convert_to_numpy=True
    )

    # Compare question with every policy vector
    results = []

    for chunk in store:
        score = cosine_sim(
            query_embedding,
            chunk["embedding"]
        )

        results.append({
            "chunk_id": chunk["chunk_id"],
            "policy_id": chunk["policy_id"],
            "text": chunk["text"],
            "score": score
        })

    # Highest similarity first
    results.sort(key=lambda item: item["score"], reverse=True)

    return results[:k]


def retrieve_from_embeddings(query, chunks, embeddings, k=3):
    """Retrieve top-k chunks using precomputed embeddings."""

    query_embedding = embedding_model.encode(
        query,
        convert_to_numpy=True
    )

    results = []

    for chunk, embedding in zip(chunks, embeddings):
        score = cosine_sim(query_embedding, embedding)

        results.append({
            "chunk_id": chunk["chunk_id"],
            "policy_id": chunk["policy_id"],
            "text": chunk["text"],
            "start": chunk.get("start"),
            "end": chunk.get("end"),
            "score": score
        })

    results.sort(key=lambda item: item["score"], reverse=True)

    return results[:k]

def get_evaluation_questions():
    """Return 12 customer questions with their expected policy IDs."""

    return [
        {
            "question": "My food reached after an hour, do I get anything for the wait?",
            "expected": "P01"
        },
        {
            "question": "How long until the money is back in my bank account after cancelling?",
            "expected": "P02"
        },
        {
            "question": "They forgot to include my raita",
            "expected": "P03"
        },
        {
            "question": "The biryani was stone cold and soggy when it arrived",
            "expected": "P04"
        },
        {
            "question": "Amount debited from my UPI but the order did not go through",
            "expected": "P05"
        },
        {
            "question": "Can I pay by cash for a 3000 rupee order?",
            "expected": "P06"
        },
        {
            "question": "I changed my mind right after placing the order, any charge?",
            "expected": "P07"
        },
        {
            "question": "Can I use two coupons together?",
            "expected": "P08"
        },
        {
            "question": "I got a new SIM and need to update my registered number",
            "expected": "P09"
        },
        {
            "question": "The app freezes whenever I open the cart",
            "expected": "P10"
        },
        {
            "question": "Do Gold members pay delivery fee on small orders?",
            "expected": "P11"
        },
        {
            "question": "Nobody solved my issue for three days, who do I talk to?",
            "expected": "P12"
        }
    ]


def keyword_retrieve(query, chunks, k=3):
    """Rank chunks by the number of matching query keywords."""

    query_words = {
        word.lower()
        for word in re.findall(r"\b[a-zA-Z]+\b", query)
        if word.lower() not in ENGLISH_STOP_WORDS
    }

    results = []

    for chunk in chunks:
        chunk_words = {
            word.lower()
            for word in re.findall(r"\b[a-zA-Z]+\b", chunk["text"])
        }

        score = len(query_words.intersection(chunk_words))

        results.append({
            "chunk_id": chunk["chunk_id"],
            "policy_id": chunk["policy_id"],
            "text": chunk["text"],
            "start": chunk.get("start"),
            "end": chunk.get("end"),
            "score": score
        })

    results.sort(key=lambda item: item["score"], reverse=True)

    return results[:k]



def get_fixed_chunk_policy(result, section_chunks, policy_text):
    """Return every policy section overlapped by a fixed-size chunk."""

    if result["start"] is None or result["end"] is None:
        return []

    matching_policies = []

    for section in section_chunks:
        section_start = policy_text.find(section["text"])
        section_end = section_start + len(section["text"])

        if (
            result["start"] < section_end
            and result["end"] > section_start
        ):
            matching_policies.append(section["policy_id"])

    return matching_policies



def evaluate_retrieval(
    questions,
    section_chunks,
    section_embeddings,
    fixed_chunks,
    fixed_embeddings,
    policy_text
):
    """Evaluate section, fixed-size and keyword retrieval."""

    methods = {
        "Section Semantic": [],
        "Fixed Semantic": [],
        "Keyword": []
    }

    print("\nRETRIEVAL EVALUATION RESULTS")
    print("=" * 100)

    for item in questions:
        query = item["question"]
        expected = item["expected"]

        section_results = retrieve_from_embeddings(
            query, section_chunks, section_embeddings, k=3
        )

        fixed_results = retrieve_from_embeddings(
            query, fixed_chunks, fixed_embeddings, k=3
        )

        keyword_results = keyword_retrieve(
            query, section_chunks, k=3
        )

        section_policies = [[r["policy_id"]] for r in section_results]

        fixed_policies = [
        get_fixed_chunk_policy(r, section_chunks, policy_text)
        for r in fixed_results
        ]

        keyword_policies = [[r["policy_id"]] for r in keyword_results]

        methods["Section Semantic"].append(section_policies)
        methods["Fixed Semantic"].append(fixed_policies)
        methods["Keyword"].append(keyword_policies)

        print("\nQuestion:", query)
        print("Expected:", expected)
        print("Section Semantic:", section_policies[0])
        print(
            "Fixed Semantic:",
            fixed_results[0]["chunk_id"],
            "->",
            fixed_policies[0]
        )
        print("Keyword:", keyword_policies[0])
        print("Section Semantic:", section_policies[0][0])
        print("Fixed Semantic:", fixed_results[0]["chunk_id"], "->", fixed_policies[0])
        print("Keyword:", keyword_policies[0][0])

    print("\n" + "=" * 100)
    print("SUMMARY: HIT@1 AND HIT@3")
    print("=" * 100)

    for method, predictions in methods.items():
        hit1 = 0
        hit3 = 0

        for item, results in zip(questions, predictions):
            expected = item["expected"]

            if expected in results[0]:
                hit1 += 1

            retrieved_policies = {
                policy
                for result in results
                for policy in result
            }

            if expected in retrieved_policies:
                hit3 += 1

        total = len(questions)

        print(f"\n{method}")
        print(f"Hit@1: {hit1}/{total} ({hit1 / total * 100:.2f}%)")
        print(f"Hit@3: {hit3}/{total} ({hit3 / total * 100:.2f}%)")

    return methods
    questions = get_evaluation_questions()

    evaluation_results = evaluate_retrieval(
        questions,
        section_chunks,
        section_embeddings,
        fixed_chunks,
        fixed_embeddings,
        policy_text
    )
if __name__ == "__main__":
    # 1. Load policy handbook
    policy_text = load_policy_text()

    # 2. Create both types of chunks
    section_chunks = section_chunker(policy_text)
    fixed_chunks = fixed_size_chunker(policy_text)

    print("TOTAL HANDBOOK CHARACTERS:", len(policy_text))

    print("\nSECTION CHUNKER")
    print("Number of chunks:", len(section_chunks))

    for chunk in section_chunks:
        print(chunk["chunk_id"], "-", chunk["text"].splitlines()[0])

    print("\nFIXED-SIZE CHUNKER")
    print("Number of chunks:", len(fixed_chunks))

    # 3. Show examples of arbitrary chunk boundaries
    print("\nTHREE EXAMPLES OF ARBITRARY CHUNK BOUNDARIES")

    shown = 0

    for chunk in fixed_chunks:
        if chunk["end"] == len(policy_text):
            continue

        last_char = policy_text[chunk["end"] - 1]
        next_char = policy_text[chunk["end"]]

        if last_char not in ".!?\n":
            if last_char.isalpha() and next_char.isalpha():
                boundary_type = "MID-WORD"
            else:
                boundary_type = "MID-SENTENCE"

            print(f"\n{chunk['chunk_id']} - {boundary_type}")
            print(repr(chunk["text"]))
            shown += 1

        if shown == 3:
            break

    # 4. Load sentence embedding model
    print("\nLOADING SENTENCE EMBEDDING MODEL")

    

    # 5. Generate embeddings
    section_embeddings = create_embeddings(section_chunks, embedding_model)
    fixed_embeddings = create_embeddings(fixed_chunks, embedding_model)

    print("\nEMBEDDING RESULTS")
    print("Section embeddings:", section_embeddings.shape)
    print("Fixed-size embeddings:", fixed_embeddings.shape)

    # 6. Validate our cosine similarity implementation
    combined_embeddings = np.vstack([
        section_embeddings,
        fixed_embeddings
    ])

    verify_cosine_similarity(combined_embeddings)
    save_policy_store(section_chunks, section_embeddings)
    questions = get_evaluation_questions()

    evaluation_results = evaluate_retrieval(
        questions,
        section_chunks,
        section_embeddings,
        fixed_chunks,
        fixed_embeddings,
        policy_text
)
