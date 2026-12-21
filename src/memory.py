import re
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


MAX_CONTEXT_TOKENS = 150


class Memory:
    """
    Stores conversation history, key facts and vector memories.
    """

    def __init__(self):
        self.buffer = []
        self.key_facts = {}
        self.vector_memories = []

        self.embedding_model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2"
        )

        self.turn_number = 0

    def add_message(self, role, text):
        """Store a conversation message."""

        self.buffer.append({
            "role": role,
            "text": text
        })

        if role == "user":
            self.turn_number += 1
            self.update_key_facts(text)

            embedding = self.embedding_model.encode([text])[0]

            self.vector_memories.append({
                "turn": self.turn_number,
                "text": text,
                "embedding": embedding
            })

    def update_key_facts(self, text):
        """Extract useful facts from customer messages."""

        name_match = re.search(
            r"\b(?:I am|My name is)\s+([A-Za-z]+)",
            text,
            re.IGNORECASE
        )

        city_match = re.search(
            r"\bfrom\s+([A-Za-z]+)",
            text,
            re.IGNORECASE
        )

        order_match = re.search(
            r"\bORD\d{6}\b",
            text,
            re.IGNORECASE
        )

        if name_match:
            self.key_facts["name"] = name_match.group(1)

        if city_match:
            self.key_facts["city"] = city_match.group(1)

        if order_match:
            self.key_facts["last_order_id"] = order_match.group(0).upper()

    def get_fact(self, key, default=None):
        """Retrieve a saved fact safely."""

        return self.key_facts.get(key, default)

    def history_for_prompt(self):
        """Return recent messages within the approximate word limit."""

        selected = []
        word_count = 0

        for message in reversed(self.buffer):
            message_words = len(message["text"].split())

            if word_count + message_words > MAX_CONTEXT_TOKENS:
                break

            selected.insert(0, message)
            word_count += message_words

        return selected

    def recall(self, query, k=2):
        """Retrieve the most relevant previous user messages."""

        if not self.vector_memories:
            return []

        query_embedding = self.embedding_model.encode([query])[0]

        stored_embeddings = [
            item["embedding"]
            for item in self.vector_memories
        ]

        scores = cosine_similarity(
            [query_embedding],
            stored_embeddings
        )[0]

        ranked_indices = scores.argsort()[::-1][:k]

        return [
            {
                "turn": int(index_item["turn"]),
                "text": index_item["text"],
                "score": float(scores[index])
            }
            for index in ranked_indices
            for index_item in [self.vector_memories[index]]
        ]

    def clear(self):
        """Clear all memory for a fresh session."""

        self.buffer.clear()
        self.key_facts.clear()
        self.vector_memories.clear()
        self.turn_number = 0


# Backward compatibility with the earlier class name.
ConversationMemory = Memory