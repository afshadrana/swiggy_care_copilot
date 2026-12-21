# Part E — Agent, Tools and Memory Report



## 1. Agent Architecture



The Swiggy Care Copilot uses a single agent to coordinate customer support tasks.



The agent follows a Perceive → Reason → Act → Observe workflow:



1. **Perceive:** Accepts the customer's message, detects order IDs and classifies the ticket.

2. **Reason:** Validates the input and selects the required tools using routing rules.

3. **Act:** Calls order lookup, delay compensation, refund-risk prediction or policy retrieval tools.

4. **Observe:** Collects tool results and passes them to the response generator.

5. **Respond:** Returns an answer and records the interaction in conversation memory.



The agent uses four tools:



- `get\_order\_details()` — retrieves order information.

- `check\_delay\_compensation()` — calculates compensation under policy P01.

- `predict\_refund\_risk()` — predicts refund risk using model version 2.

- `search\_policy()` — retrieves relevant policy chunks using Part D RAG.



Each trace entry records the thought, action, action input and observation.



## 2. Tool Validation



The tools were tested individually.



| Tool | Test result |

|---|---|

| get\_order\_details | Correct order details returned |

| check\_delay\_compensation | Correct delay and compensation returned |

| predict\_refund\_risk | Probability and risk level returned |

| search\_policy | Relevant policy chunks retrieved |



Order ID validation checks the format `ORD` followed by exactly six digits.



- Malformed ID `ORD00026`: rejected before any tool call.

- Valid but missing ID `ORD999999`: order lookup called once; the agent returned a polite not-found response.

- Empty message: rejected without tool execution.



## 3. Conversation Memory



The `Memory` class maintains three types of memory:



**Conversation buffer**

- Stores user and AI messages with their roles.

- Maintains the complete conversation history.



**Key facts**

- Extracts the customer's name, city and latest order ID.

- Uses dictionary `.get()` for safe retrieval of missing facts.



**Vector memory**

- Embeds each user message using `all-MiniLM-L6-v2`.

- Stores the embedding with its turn number.

- Retrieves the two most relevant previous user messages using cosine similarity.



The prompt context is limited to approximately 150 whitespace-separated words. Older messages are excluded from the prompt view when the limit is reached, but remain in the conversation buffer and vector memory.



## 4. Scripted 12-Turn Conversation



One session was used for all 12 customer messages.



| Turn | Customer message | Agent response / result | Tools called | Prompt words | Older messages excluded |

|---:|---|---|---|---:|---:|

| 1 | Hi, I am Aarav from Pune. | Greeting returned. | None | 17 | 0 |

| 2 | My order ORD000266 was very late. | 104-minute delay; ₹100 compensation under P01; HIGH risk at 68.67%. | Order details, compensation, risk | 72 | 0 |

| 3 | Will I get any compensation for it? | Remembered ORD000266 and returned the same ₹100 compensation result. | Order details, compensation, risk | 128 | 0 |

| 4 | Also what is the refund timeline for UPI? | UPI refund takes 2–3 business days after approval. Source P02. | Policy search | 116 | 4 |

| 5 | Can I use two promo codes next time? | Only one promo code can be applied. Source P08. | Policy search | 104 | 6 |

| 6 | How do I change my registered mobile number? | Change through account settings after OTP verification on the existing number. Source P09. | Policy search | 148 | 7 |

| 7 | Do Gold members get free delivery? | Free delivery on orders above ₹199 and priority care. Source P11. | Policy search | 142 | 8 |

| 8 | The app freezes on the cart page. | Update the app and clear its cache; raise a care ticket if unresolved. Source P10. | Policy search | 146 | 10 |

| 9 | What is the cancellation fee after the restaurant accepts? | Cancellation fee is 50% after restaurant acceptance. Source P07. | Policy search | 147 | 13 |

| 10 | Is Cash on Delivery allowed for a 2500 rupee order? | COD is available only up to ₹2,000; larger orders require online payment. Source P06. | Policy search | 150 | 15 |

| 11 | Remind me which order I complained about and what is my name? | Recalled the name Aarav and order ORD000266. | None | 134 | 16 |

| 12 | What did I ask earlier about changing my number? | Recalled the earlier registered-mobile-number question. | None | 145 | 17 |



### Selected memory retrieval results



- Turn 11 retrieved the original order complaint from turn 2 with similarity **0.4922**.

- Turn 12 retrieved the mobile-number question from turn 6 with similarity **0.5552**.

- Final key facts: name = Aarav, city = Pune, last order ID = ORD000266.

- Total user turns: 12.

- Total stored messages: 24 (12 user messages and 12 AI responses).



## 5. Scenario Testing



Eight independent scenarios were tested using fresh sessions.



| Scenario | Expected behaviour | Result |

|---:|---|---|

| 1 | 104-minute delay → ₹100 compensation | PASS |

| 2 | 58-minute delay → ₹50 compensation | PASS |

| 3 | 30-minute delay → ₹50 compensation | PASS |

| 4 | 29-minute delay → ₹0 compensation | PASS |

| 5 | 8-minute delay → ₹0 compensation | PASS |

| 6 | Missing order → polite refusal; only order lookup | PASS |

| 7 | Malformed order ID → validation refusal; no tools | PASS |

| 8 | Card refund question → P02 policy retrieval | PASS |



**Final result: 8/8 scenarios passed.**



## 6. Why a Single Agent Was Used



A single agent is appropriate because the project has a focused customer-support workflow and a shared customer conversation.

Order lookup, compensation calculation, risk prediction and policy retrieval are closely related tasks.

A single routing layer makes it easier to maintain session memory and preserve context between customer questions.

It also simplifies debugging because every tool call is recorded in one execution trace.

For the current synthetic dataset and project scope, multiple agents would add unnecessary coordination overhead.

If the system grows, it could be separated into an Order and Refund Agent, a Policy RAG Agent and a Ticket Triage Agent.

The Order and Refund Agent would handle order details, compensation and refund-risk predictions.

The Policy RAG Agent would retrieve policy evidence and prepare policy-grounded answers.

The Ticket Triage Agent would classify incoming tickets and route them to the appropriate specialist.

Handoffs should include the order ID, customer/session reference, intent, ticket category, relevant policy references, tool results, risk score and conversation summary.



## 7. Limitations and Responsible AI



- Refund-risk predictions are not refund approvals.

- High-risk cases should be reviewed by a human before an automatic rejection.

- Policy responses are grounded in retrieved policy text and include policy references.

- The response generator is a deterministic mock LLM for reproducible testing, not a production language model.

- The project uses synthetic data and should not be treated as a live Swiggy customer-support system.

- The current memory implementation is session-based and is not persistent across application restarts.



## 8. Part E Conclusion



The agent successfully integrates four tools, policy retrieval, ticket classification and three forms of conversation memory.

The 12-turn scripted conversation demonstrated context retention and relevant memory retrieval.

All eight independent scenario tests passed, including compensation thresholds, missing orders and malformed order IDs.



**Part E status: Completed.**

