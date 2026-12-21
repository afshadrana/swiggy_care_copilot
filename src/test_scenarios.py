
from src.agent import run_agent
from src.memory import Memory

scenarios = [
    {
        "message": "ORD000266 was delivered so late, what do I get?",
        "expected_delay": 104,
        "expected_compensation": 100
    },
    {
        "message": "Order ORD000047 arrived late",
        "expected_delay": 58,
        "expected_compensation": 50
    },
    {
        "message": "ORD000009 reached after a long wait",
        "expected_delay": 30,
        "expected_compensation": 50
    },
    {
        "message": "ORD000001 was a bit late",
        "expected_delay": 29,
        "expected_compensation": 0
    },
    {
        "message": "ORD000002 was fine, just checking the status",
        "expected_delay": 8,
        "expected_compensation": 0
    },
    {
        "message": "ORD999999 never reached me",
        "expected_error": "missing"
    },
    {
        "message": "Where is ORD00026?",
        "expected_error": "malformed"
    },
    {
        "message": "How long does a card refund take?",
        "expected_policy": "P02"
    }
]

passed_count = 0

for number, scenario in enumerate(scenarios, start=1):
    print("\n" + "=" * 65)
    print(f"SCENARIO {number}: {scenario['message']}")

    session = Memory()
    result = run_agent(scenario["message"], session)

    actions = [item["action"] for item in result["trace"]]

    print("ANSWER:", result["answer"])
    print("TOOLS:", actions)

    passed = False

    if scenario.get("expected_error") == "malformed":
        passed = (
            actions == []
            and "valid order ID" in result["answer"]
        )

    elif scenario.get("expected_error") == "missing":
        passed = (
            actions == ["get_order_details"]
            and any(
                phrase in result["answer"].lower()
                for phrase in [
                    "not found",
                    "couldn't find",
                    "could not find"
                ]
            )
        )

    elif "expected_delay" in scenario:
        observations = [
            item["observation"] for item in result["trace"]
        ]

        compensation = next(
            (
                item for item in observations
                if isinstance(item, dict)
                and "compensation_inr" in item
            ),
            None
        )

        if number == 5:
            passed = (
                actions == [
                    "get_order_details",
                    "predict_refund_risk"
                ]
                and compensation is None
            )
        else:
            passed = (
                compensation is not None
                and compensation["delay_min"] == scenario["expected_delay"]
                and compensation["compensation_inr"] == scenario["expected_compensation"]
                and compensation["policy_id"] == "P01"
            )

    elif "expected_policy" in scenario:
        passed = (
            "search_policy" in actions
            and scenario["expected_policy"] in result["answer"]
        )

    if passed:
        passed_count += 1

    print("RESULT:", "PASS" if passed else "FAIL")

print("\n" + "=" * 65)
print(f"FINAL RESULT: {passed_count}/{len(scenarios)} scenarios passed.")
