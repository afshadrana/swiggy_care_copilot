
from src.agent import run_agent
from src.memory import Memory

session = Memory()

questions = [
    "Hi, I am Aarav from Pune.",
    "My order ORD000266 was very late.",
    "Will I get any compensation for it?",
    "Also what is the refund timeline for UPI?",
    "Can I use two promo codes next time?",
    "How do I change my registered mobile number?",
    "Do Gold members get free delivery?",
    "The app freezes on the cart page.",
    "What is the cancellation fee after the restaurant accepts?",
    "Is Cash on Delivery allowed for a 2500 rupee order?",
    "Remind me which order I complained about and what is my name?",
    "What did I ask earlier about changing my number?"
]

for turn, question in enumerate(questions, start=1):

    print("\n" + "=" * 70)
    print(f"TURN {turn}: {question}")

    result = run_agent(question, session)

    print("\nANSWER:")
    print(result["answer"])

    print("\nTOOLS CALLED:")
    print([item["action"] for item in result["trace"]])

    buffer = session.history_for_prompt()
    buffer_words = sum(
        len(item["text"].split()) for item in buffer
    )

    all_messages = len(session.buffer)
    excluded_messages = all_messages - len(buffer)

    print("\nMEMORY BUFFER:")
    print(f"All stored messages: {all_messages}")
    print(f"Messages included in prompt: {len(buffer)}")
    print(f"Words included in prompt: {buffer_words} / 150")
    print(f"Older messages excluded from prompt: {excluded_messages}")

    print("\nRECALLED TURNS:")
    if result.get("memory"):
        for item in result["memory"]["recalled_turns"]:
            print(
                f"Turn {item['turn']}: {item['text']} "
                f"(similarity: {item['score']:.4f})"
            )

    print("\n" + "=" * 70)

print("\nFINAL KEY FACTS:")
print(session.key_facts)

print("\nTOTAL USER TURNS:")
print(session.turn_number)
