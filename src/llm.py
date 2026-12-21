
from src.rag import retrieve
from pathlib import Path

PROMPT_PATH = Path("prompts/system_prompt.md")
MIN_SCORE = 0.20


def build_prompt(query, chunks, history=None):
    """
    Build a structured prompt using system rules,
    retrieved policy chunks, and conversation history.
    """
    system_prompt = PROMPT_PATH.read_text(encoding="utf-8")

    context_parts = []

    for chunk in chunks:
        policy_id = chunk.get("policy_id")
        source = f"[{policy_id}]" if policy_id else "[MEMORY]"
        context_parts.append(f"{source}\n{chunk['text']}")

    if history:
        for item in history:
            context_parts.append(f"[MEMORY]\n{item}")

    context = "\n\n".join(context_parts)

    prompt = f"""
{system_prompt}

## Customer Question
{query}

## Retrieved Context
{context if context else "No relevant context available."}

## Instruction
Answer the customer using only the retrieved context.
"""
    return prompt.strip()


def mock_llm(prompt):
    """
    Deterministic mock LLM.
    Combines order, compensation, refund-risk,
    policy and conversation-memory observations.
    """
    import ast
    import re

    if "## Retrieved Context" not in prompt:
        return "No relevant information is available."

    context = prompt.split("## Retrieved Context", 1)[1]
    context = context.split("## Instruction", 1)[0].strip()

    if not context or context == "No relevant context available.":
        return "No relevant information is available."

    # Extract conversation memory.
    memory_blocks = [
        block for block in context.split("\n\n")
        if block.startswith("[MEMORY]")
    ]
    memory_text = "\n".join(memory_blocks)

    # Extract the customer's question.
    query_section = prompt.split("## Customer Question", 1)[1]
    query = query_section.split("## Retrieved Context", 1)[0].strip().lower()

    # Handle greetings.
    if query.startswith(("hi", "hello", "hey", "good morning",
                         "good afternoon")):
        return "Hello! How can I help you with your Swiggy order today?"

    # Answer questions using stored key facts.
    if "which order" in query and "name" in query:
        name_match = re.search(
            r"'name':\s*'([^']+)'", memory_text
        )
        order_match = re.search(
            r"'last_order_id':\s*'([^']+)'", memory_text
        )

        name = name_match.group(1) if name_match else None
        order_id = order_match.group(1) if order_match else None

        if name and order_id:
            return (
                f"Your name is {name}, and the order you "
                f"previously complained about was {order_id}."
            )

        return "I could not find both your name and order ID in our conversation memory."

    # Answer questions using recalled previous turns.
    if "what did i ask" in query or "earlier about" in query:
        recalled_match = re.search(
            r"Previous user turn (\d+):\s*(.*?)\s*\(similarity:",
            memory_text
        )

        if recalled_match:
            return (
                f"Earlier, you asked: "
                f"'{recalled_match.group(2)}'"
            )

        return "I could not find that earlier question in conversation memory."

    # Read observations returned by tools.
    observations = {}

    for block in context.split("\n\n"):
        if not block.startswith("[TOOL]"):
            continue

        content = block.replace("[TOOL]", "", 1).strip()

        try:
            data = ast.literal_eval(content)
        except (ValueError, SyntaxError):
            continue

        if not isinstance(data, dict) or not data.get("success"):
            continue

        if "delay_min" in data and "compensation_inr" in data:
            observations["compensation"] = data

        elif "refund_probability" in data:
            observations["risk"] = data

        elif "order_id" in data and "actual_delivery_min" in data:
            observations["order"] = data

    # Build an answer from verified tool observations.
    if observations:
        parts = []

        order = observations.get("order")
        compensation = observations.get("compensation")
        risk = observations.get("risk")

        if order:
            parts.append(
                f"Your order {order['order_id']} was delivered "
                f"{order['delay_min']} minutes later than the "
                f"promised delivery time."
            )

        if compensation:
            amount = compensation["compensation_inr"]

            if amount > 0:
                parts.append(
                    f"Under policy {compensation['policy_id']}, "
                    f"you are eligible for ₹{amount} in wallet compensation."
                )
            else:
                parts.append(
                    "Your delivery delay does not qualify for "
                    "wallet compensation under policy P01."
                )

        if risk:
            parts.append(
                f"The refund-risk model classified this order as "
                f"{risk['risk_level']} risk "
                f"({risk['refund_probability']:.2%} probability). "
                "This is a prediction, not a refund approval. "
                "High-risk cases may require human review."
            )

        return " ".join(parts)

    # Answer policy questions using retrieved policy context.
    for block in context.split("\n\n"):
        if block.startswith("[P"):
            lines = block.splitlines()
            policy_id = lines[0].strip("[]")
            policy_text = " ".join(lines[1:]).strip()

            if policy_text:
                return f"Answer: {policy_text}\nSource: [{policy_id}]"

    return "No relevant policy or order information was found."


def answer(query, history=None):
    """
    Retrieve relevant policies and refuse questions
    below the minimum similarity threshold.
    """
    chunks = retrieve(query, k=3)

    if not chunks or chunks[0]["score"] < MIN_SCORE:
        return "No policy found for this question."

    prompt = build_prompt(query, chunks, history)
    return mock_llm(prompt)


def answer_with_context(query, context_chunks, history=None):
    """
    Generate an answer using policy, tool and memory context.
    """
    prompt = build_prompt(
        query,
        context_chunks,
        history=history
    )
    return mock_llm(prompt)
