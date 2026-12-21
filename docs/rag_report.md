\# Part D — Policy RAG (Retrieval-Augmented Generation)



\## 1. Chunking Strategies



The policy handbook contains 2,976 characters and 12 policy sections (P01–P12).



Two chunking strategies were implemented:



| Chunking method | Number of chunks | Description |

|---|---:|---|

| Section-based chunking | 12 | One complete chunk per policy section |

| Fixed-size chunking | 15 | Splits the handbook into chunks of 200 characters |



\### Fixed-size chunk boundary examples



1\. \*\*fixed\_000 — Mid-sentence:\*\* Ends with "When it arrives 60 minutes or". The sentence is incomplete, so the compensation rule is not fully visible.

2\. \*\*fixed\_001 — Mid-word:\*\* Ends with "original paym". The word "payment" is split.

3\. \*\*fixed\_002 — Mid-word:\*\* Ends with "order was pl". The word "placed" is split.



Section-based chunking preserves complete policy meaning. Fixed-size chunking can split sentences and words, potentially reducing retrieval quality.



\## 2. Embeddings and Cosine Similarity



The `all-MiniLM-L6-v2` sentence-transformer model was used to generate embeddings.



| Chunking method | Embedding matrix shape |

|---|---|

| Section-based | (12, 384) |

| Fixed-size | (15, 384) |



A custom cosine similarity function was implemented using the dot product and vector magnitudes.



It was compared against `sklearn.metrics.pairwise.cosine\_similarity` using 20 vector pairs.



\- Vector pairs tested: 20

\- Largest absolute difference: 2.9802322e-08

\- Required tolerance: 1e-6

\- Result: Validation passed.



\## 3. Policy Store and Retrieval



The section-based policy chunks and their embeddings were saved in:



`data/processed/policy\_store.json`



The JSON store contains 12 entries, including chunk ID, policy ID, original text, and embedding vector.



The retrieval function embeds the customer query, calculates cosine similarity against stored policy embeddings, and returns the top three results in descending similarity order.



\## 4. Retrieval Evaluation



Twelve labelled customer questions were tested against the three retrieval methods.



| Retrieval method | Hit@1 | Hit@3 |

|---|---:|---:|

| Section Semantic | 10/12 (83.33%) | 11/12 (91.67%) |

| Fixed Semantic | 10/12 (83.33%) | 11/12 (91.67%) |

| Keyword | 5/12 (41.67%) | 8/12 (66.67%) |



\### Top-1 results for all test questions



| Customer question | Expected | Section Semantic | Fixed Semantic | Keyword |

|---|---|---|---|---|

| Food reached after an hour | P01 | P04 | P03, P04 | P04 |

| Refund after cancelling | P02 | P02 | P02 | P05 |

| Missing raita | P03 | P03 | P02, P03 | P01 |

| Cold and soggy biryani | P04 | P04 | P03, P04 | P04 |

| UPI debited, order failed | P05 | P05 | P04, P05 | P02 |

| Cash payment for ₹3,000 order | P06 | P06 | P06, P07 | P01 |

| Cancellation immediately after order | P07 | P07 | P07 | P07 |

| Combining two coupons | P08 | P08 | P07, P08 | P01 |

| Updating number after new SIM | P09 | P09 | P08, P09 | P09 |

| App freezes in cart | P10 | P10 | P10, P11 | P10 |

| Gold delivery fee on small orders | P11 | P11 | P06, P07 | P11 |

| Issue unresolved for three days | P12 | P03 | P12 | P02 |



For fixed-size semantic retrieval, a chunk is counted as correct when it overlaps the correct policy section.



\### Keyword retrieval failures



Keyword matching struggled with differences between customer language and policy terminology:



\- "Money back in my bank" versus "refund to original payment method".

\- "Forgot to include my raita" versus "missing item".

\- "UPI amount debited" versus "money deducted".

\- "Pay cash" versus "Cash on Delivery (COD)".

\- "Two coupons together" versus "promo codes cannot be combined".

\- "New SIM" versus "mobile number change".

\- "Nobody solved my issue" versus "escalation".



Semantic retrieval can identify related meanings even when exact words differ.



\### Semantic retrieval failures



\- Late delivery compensation was incorrectly matched to P04 (food quality), possibly because of overlapping language about food arriving.

\- The escalation question was incorrectly matched to P03 (missing or wrong items). The customer used general wording, while P12 uses terms such as unresolved issues and senior care escalation.



\## 5. Retrieval Method Selection



Section-based semantic retrieval was selected for the policy assistant.



It achieved 83.33% Hit@1 and 91.67% Hit@3. It also preserves complete policy sections, making it easier to provide accurate policy context.



Fixed-size retrieval achieved the same scores but can return chunks spanning multiple policies. Keyword retrieval performed less effectively because it depends on exact word overlap.



\## 6. Limitations



The evaluation uses 12 synthetic questions and a small policy handbook. These results should not be treated as proof of production-level accuracy. More questions, paraphrases, and real-world language variations would be needed for a reliable deployment evaluation.

## 7. Prompt Engineering and Deterministic Mock LLM

A structured system prompt was created in `prompts/system_prompt.md`.

The prompt contains five required sections:
- Goal: Define the customer-care assistant's role.
- Context: Supply retrieved policies and conversation memory.
- Constraints: Answer only from context, cite policy IDs, avoid invented information, and keep answers under 80 words.
- Format: Use a consistent answer and source format.
- Examples: Include one policy-based answer and one out-of-scope refusal.

The `build_prompt()` function combines the system prompt, customer question, retrieved policy chunks, and optional conversation history.

The deterministic `mock_llm()` function generates its response using the first context chunk. It includes the source policy ID. When no relevant context is supplied, it returns exactly:

`No policy found for this question.`

This prototype does not call an external LLM or require a paid API.

## 8. End-to-End Answer Pipeline

The `answer()` function connects semantic retrieval and prompt generation.

Processing steps:
1. Receive a customer question.
2. Retrieve the top three policy chunks using MiniLM embeddings and cosine similarity.
3. Compare the top result's similarity score against `MIN_SCORE = 0.20`.
4. If the score is below the threshold, refuse the question.
5. Otherwise, build the prompt and call the deterministic mock LLM.

The complete pipeline was tested successfully.

Example:

Customer question: My UPI payment was deducted but my order was not placed.

Generated response:

Answer: If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours.

Source: [P05]

## 9. Hallucination and Out-of-Scope Evaluation

A single minimum similarity threshold of 0.20 was applied to all 15 evaluation questions.

| Evaluation metric | Result |
|---|---:|
| Correct in-scope policy citations | 10/12 (83.33%) |
| Incorrect in-scope policy citations | 2/12 |
| In-scope questions incorrectly refused | 0 |
| Out-of-scope questions correctly refused | 3/3 (100%) |

### Out-of-scope questions

| Question | Top-1 similarity | Result |
|---|---:|---|
| What is the capital of Australia? | 0.0207 | Refused |
| Recommend a good laptop under 60000 rupees | 0.1381 | Refused |
| How do I invest in mutual funds? | 0.0462 | Refused |

### In-scope retrieval errors

1. The late-delivery compensation question retrieved P04 instead of P01. The words relating to food arrival and delivery overlapped with the food-quality policy.
2. The unresolved-complaint escalation question retrieved P03 instead of P12. The wording did not closely match the escalation terminology in the policy.

The threshold successfully rejected all three out-of-scope questions without refusing any in-scope question. However, a similarity threshold alone cannot guarantee correct policy retrieval. Further improvements could include reranking, better query wording, and additional evaluation questions.

## 10. RAG Compared With Fine-Tuning

RAG is useful when customer-care policies change frequently because the policy documents can be updated without retraining a model.

For example, if the late-delivery compensation threshold changes from 30 minutes to 45 minutes, updating P01 in the policy store is sufficient.

RAG also provides traceability by returning the policy section used to answer a customer.

Fine-tuning is more suitable when the goal is to teach a model a repeated task or behaviour using labelled examples.

In this project, the Part C ticket classifier is better suited to categorising tickets into six fixed categories because it learns from labelled ticket examples.

Similarly, the Part B refund-risk model learns relationships between structured order features and refund outcomes. Retrieving policy documents would not replace these supervised prediction tasks.

The project therefore uses supervised machine learning for prediction and classification, and RAG for policy-based question answering.

## 11. Part D Conclusion

Part D implemented policy section chunking, fixed-size chunking, MiniLM embeddings, custom cosine similarity, policy storage, semantic retrieval, keyword retrieval, retrieval evaluation, prompt engineering, and a deterministic mock LLM.

The selected section-based semantic retrieval achieved 83.33% Hit@1 and 91.67% Hit@3. The end-to-end answer pipeline correctly cited 10 of 12 in-scope questions and refused all three out-of-scope questions using a threshold of 0.20.

The main remaining limitation is incorrect retrieval for some semantically ambiguous questions. The prototype demonstrates policy-grounded answering, but should retain human review for consequential refund decisions.



