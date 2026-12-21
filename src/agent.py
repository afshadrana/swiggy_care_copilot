
import re

from src.text import classify_ticket
from src.tools import (
    get_order_details,
    check_delay_compensation,
    predict_refund_risk,
    search_policy
)
from src.memory import Memory
from src.llm import answer_with_context


def classify_customer_ticket(message):
    """Classify a customer's support message."""

    category, confidence = classify_ticket(message)

    return {
        "category": str(category),
        "confidence": float(confidence)
    }


def run_agent(message, session):
    """
    Swiggy Care Copilot agent.
    Perceive -> Reason -> Act -> Observe.
    """

    trace = []
    context_chunks = []

    # ---------------------------------
    # 1. PERCEIVE
    # ---------------------------------

    if not isinstance(message, str) or not message.strip():
        return {
            "answer": "Please enter a valid message.",
            "trace": [],
            "success": False
        }

    message = message.strip()

    order_ids = re.findall(
        r"\bORD\d+\b",
        message,
        re.IGNORECASE
    )

    malformed_ids = [
        order_id for order_id in order_ids
        if not re.fullmatch(r"ORD\d{6}", order_id, re.IGNORECASE)
    ]

    if malformed_ids:
        return {
            "answer": "Please provide a valid order ID in the format ORD followed by 6 digits.",
            "trace": [],
            "success": False
        }

    ticket_result = classify_customer_ticket(message)

    category = ticket_result["category"]

    order_id = (
        order_ids[0].upper()
        if order_ids else None
    )

    # ---------------------------------
    # 2. REASON
    # ---------------------------------

    if not isinstance(session, Memory):
        return {
            "answer": "Invalid conversation session.",
            "trace": [],
            "success": False
        }

    previous_history = session.history_for_prompt()

    previous_user_messages = [
        item["text"].lower()
        for item in session.buffer
        if item["role"] == "user"
    ]

    previous_late_delivery = any(
        any(term in old_message for term in [
            "late", "delay", "delayed",
            "not arrived", "not delivered"
        ])
        for old_message in previous_user_messages
    )

    current_late_delivery = any(
        term in message.lower()
        for term in [
           "late", "delay", "delayed", "not arrived",
           "not delivered", "long wait"
       ]
   )

    compensation_followup = any(
        term in message.lower()
        for term in [
            "compensation", "compensate",
            "credit", "will i get",
            "will i receive"
        ]
    )

    remembered_order = session.get_fact("last_order_id")

    if (
        order_id is None
        and previous_late_delivery
        and compensation_followup
    ):
        order_id = remembered_order

    late_delivery_request = (
        current_late_delivery
        or (
            previous_late_delivery
            and compensation_followup
        )
    )
    greeting_request = message.lower().startswith(
        ("hi", "hello", "hey", "good morning", "good afternoon")
    )

    memory_question = any(
        term in message.lower()
        for term in [
            "remind me",
            "my name",
            "which order",
            "what did i ask",
            "what did i say",
            "earlier about",
            "previously asked"
        ]
    )

    explicit_policy_question = any(
        term in message.lower()
        for term in [
            "refund", "policy", "promo", "coupon", "gold",
            "membership", "cash on delivery", "cod",
            "cancel", "cancellation", "mobile number",
            "registered number", "app freezes", "card", "upi"
        ]
    )

    policy_question = (
        (order_id is None or explicit_policy_question)
        and not memory_question
        and not greeting_request
    )
    thought = (
        f"Ticket category is {category}. "
        f"Order ID: {order_id or 'none'}. "
        f"Late-delivery request: {late_delivery_request}. "
        f"Policy search required: {policy_question}."
    )

    # ---------------------------------
    # 3. ACT
    # ---------------------------------

    if order_id:

        # Get order details first.
        details = get_order_details(order_id)

        trace.append({
            "thought": thought,
            "action": "get_order_details",
            "action_input": {"order_id": order_id},
            "observation": details
        })

        if not details["success"]:
            final_answer = (
                "I'm sorry, but I couldn't find that order. "
                "Please check the order ID and try again."
            )

            session.add_message("user", message)
            session.add_message("AI", final_answer)

            return {
                "answer": final_answer,
                "ticket": ticket_result,
                "trace": trace,
                "success": False
            }

        context_chunks.append({
            "policy_id": "TOOL",
            "text": str(details)
        })

        # Compensation for late-delivery queries.
        if late_delivery_request:

            compensation = check_delay_compensation(order_id)

            trace.append({
                "thought": "Check compensation eligibility under P01.",
                "action": "check_delay_compensation",
                "action_input": {"order_id": order_id},
                "observation": compensation
            })

            context_chunks.append({
                "policy_id": "TOOL",
                "text": str(compensation)
            })

        # Every valid order ID triggers risk prediction.
        risk = predict_refund_risk(order_id)

        trace.append({
            "thought": "Assess the order's refund risk using model version 2.",
            "action": "predict_refund_risk",
            "action_input": {"order_id": order_id},
            "observation": risk
        })

        context_chunks.append({
            "policy_id": "TOOL",
            "text": str(risk)
        })

    # Policy search when required.
    if policy_question:

        policy_query = message

        if category == "late_delivery":
            policy_query += (
                " late delivery delay compensation wallet credit P01"
            )

        policy_result = search_policy(policy_query)

        trace.append({
            "thought": "Retrieve relevant information from the policy handbook.",
            "action": "search_policy",
            "action_input": {"query": policy_query},
            "observation": policy_result
        })

        if policy_result["success"]:
            for result in policy_result["results"]:
                context_chunks.append({
                    "policy_id": result["policy_id"],
                    "text": result["text"]
                })

    # ---------------------------------
    # 4. OBSERVE
    # ---------------------------------

    # Key facts and older vector memories.
    memory_context = [
        {
            "policy_id": None,
            "text": f"Customer key facts: {session.key_facts}"
        }
    ]

    recalled = session.recall(message, k=2)

    for item in recalled:
        memory_context.append({
            "policy_id": None,
            "text": (
                f"Previous user turn {item['turn']}: "
                f"{item['text']} "
                f"(similarity: {item['score']:.4f})"
            )
        })

    history_context = [
        f"{item['role']}: {item['text']}"
        for item in previous_history
    ]

    all_context = memory_context + context_chunks

    final_answer = answer_with_context(
        message,
        all_context,
        history=history_context
    )

    session.add_message("user", message)
    session.add_message("AI", final_answer)

    return {
        "answer": final_answer,
        "ticket": ticket_result,
        "trace": trace,
        "memory": {
            "key_facts": session.key_facts,
            "buffer": session.history_for_prompt(),
            "recalled_turns": recalled
        },
        "success": True
    }
