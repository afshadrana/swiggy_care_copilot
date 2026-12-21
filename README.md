# Swiggy Care Copilot



**An AI-powered customer care assistant for refund-risk prediction, ticket classification, policy-based answers, and customer-support automation.**



## Project Overview



Swiggy Care Copilot is an end-to-end AI/ML portfolio project that demonstrates how machine learning, natural language processing, Retrieval-Augmented Generation (RAG), conversational memory, and APIs can work together in a customer-support workflow.



The system helps customer-care agents:

- Predict the likelihood of a refund request.

- Classify customer support tickets.

- Retrieve relevant information from policy documents.

- Answer customer queries using policy context.

- Retrieve order details and calculate late-delivery compensation.

- Remember relevant information across a conversation.

- Prioritize high-risk cases for human review.



**Note:** This is an educational project built using synthetic food-delivery data. It is not an official Swiggy product.



## Key Features



### 1. Refund-Risk Prediction

- Logistic Regression, Random Forest, and XGBoost models evaluated.

- Hyperparameter tuning and cross-validation.

- Customer segmentation using K-Means.

- Feature importance and city-group fairness analysis.

- Tuned XGBoost model with a configurable risk threshold.



### 2. Customer Ticket Classification

- Text cleaning and preprocessing.

- Bag-of-Words and TF-IDF.

- Manual TF-IDF implementation.

- Logistic Regression baseline.

- Sentence embeddings using MiniLM.

- PyTorch MLP classifier for six ticket categories.



### 3. Policy-Based RAG

- Policy documents divided into searchable chunks.

- Sentence embeddings using `all-MiniLM-L6-v2`.

- Cosine similarity-based retrieval.

- Top-k policy retrieval and retrieval evaluation.

- Context-grounded answers with policy references.

- Refusal behaviour for unsupported questions.



### 4. Customer Support Agent

- Perceive–Reason–Act–Observe workflow.

- Order lookup and delay compensation tools.

- Refund-risk prediction tool.

- Policy search tool.

- Conversation buffer, key facts, and vector memory.

- Input validation and scenario testing.



### 5. FastAPI Deployment

- REST API endpoints.

- Swagger UI documentation.

- Request logging and response-time tracking.

- Real-time prediction and CSV batch prediction.



## System Architecture



```text

Customer Message

&#x20;      |

&#x20;      v

FastAPI Application

&#x20;      |

&#x20;      v

Customer Support Agent

&#x20;      |

&#x20;      +-------------------+

&#x20;      |                   |

&#x20;      v                   v

Ticket Classification   Conversation Memory

&#x20;      |

&#x20;      v

Agent Reasoning

&#x20;      |

&#x20;      +--------------------------+

&#x20;      |             |            |

&#x20;      v             v            v

&#x20;  Order Tools    Policy RAG   Refund-Risk

&#x20;                              Prediction

&#x20;      |             |            |

&#x20;      +-------------+------------+

&#x20;                    |

&#x20;                    v

&#x20;             Contextual Answer

&#x20;                    |

&#x20;                    v

&#x20;              API Response

```



## Technology Stack



| Area | Technologies |

|---|---|

| Language | Python |

| Data processing | Pandas, NumPy |

| Machine learning | Scikit-learn, XGBoost |

| Deep learning | PyTorch |

| NLP | NLTK, TF-IDF |

| Embeddings | Sentence Transformers, MiniLM |

| API | FastAPI, Uvicorn |

| Data storage | CSV, JSON, Pickle |

| Testing | Python scripts and scenario tests |

| Version control | Git, GitHub |



## Project Structure



```text

swiggy_care_copilot/

│

├── data/

│   ├── raw/

│   └── processed/

│

├── docs/

│   ├── agent_report.md

│   ├── api_log.md

│   ├── data_audit.md

│   ├── eda_findings.md

│   ├── model_card.md

│   ├── modelling_report.md

│   ├── rag_report.md

│   └── text_report.md

│

├── models/

│   ├── model_v1.pkl

│   ├── model_v2.pkl

│   ├── segmenter.pkl

│   ├── ticket_tfidf_v1.pkl

│   ├── ticket_mlp_v1.pt

│   └── model_registry.md

│

├── prompts/

│   └── system_prompt.md

│

├── src/

│   ├── agent.py

│   ├── api.py

│   ├── data.py

│   ├── features.py

│   ├── generate_data.py

│   ├── llm.py

│   ├── memory.py

│   ├── predict.py

│   ├── rag.py

│   ├── segments.py

│   ├── text.py

│   ├── tools.py

│   ├── train.py

│   ├── train_text.py

│   ├── train_text_mlp.py

│   ├── test_agent_session.py

│   └── test_scenarios.py

│

├── requirements.txt

└── README.md

```



## Installation



### Prerequisites

- Python 3.12

- Git

- Windows, Linux, or macOS

- CPU-compatible environment; a GPU is not required.



### 1. Clone the repository



```bash

git clone https://github.com/afshadrana/swiggy_care_copilot.git

cd swiggy_care_copilot

```



### 2. Create a virtual environment



Windows PowerShell:



```powershell

python -m venv venv

.\\venv\\Scripts\\Activate.ps1

```



Linux/macOS:



```bash

python -m venv venv

source venv/bin/activate

```



### 3. Install dependencies



```bash

python -m pip install -r requirements.txt

```



For a CPU-only PyTorch installation, use the official PyTorch CPU installation instructions if your package installer does not resolve the CPU build automatically.



### 4. Run the API



```bash

uvicorn src.api:app --reload

```



Open Swagger UI:



`http://127.0.0.1:8000/docs`



The first run may download the MiniLM embedding model from Hugging Face. An internet connection is required for this initial download unless the model is already cached.



## API Endpoints



| Method | Endpoint | Purpose |

|---|---|---|

| GET | `/health` | API health check |

| POST | `/agent/chat` | Customer-care agent interaction |

| POST | `/predict/refund/{order_id}` | Predict refund risk for an order |

| GET | `/tools/order/{order_id}` | Retrieve order details |

| POST | `/tickets/classify` | Classify customer support text |

| POST | `/predict/batch` | Upload CSV and generate batch predictions |



## Model Results



### Refund-Risk Model — Tuned XGBoost



| Metric | Test Result |

|---|---:|

| Accuracy | 91.50% |

| Precision | 94.74% |

| Recall | 21.18% |

| F1-score | 34.62% |

| ROC-AUC | 79.56% |



Selected risk threshold: **0.20**



The model is intended to support prioritization and human review, not automatic refund rejection.



### Ticket Classification



| Model | Test Macro F1 |

|---|---:|

| TF-IDF + Logistic Regression | 0.95 |

| MiniLM Embeddings + PyTorch MLP | 0.9668 |



### Policy Retrieval



- Section-based retrieval Hit@1: 83.33%

- Section-based retrieval Hit@3: 91.67%

- Unsupported-question refusal tests: 3/3 passed.



### Agent Scenario Tests



**8/8 scenarios passed**, covering compensation thresholds, missing orders, malformed order IDs, and policy retrieval.



## Documentation



Detailed project reports are available in the `docs/` folder:



- Data audit and exploratory analysis.

- Model development and evaluation.

- Ticket classification experiments.

- RAG retrieval evaluation.

- Agent architecture and memory testing.

- API testing and monitoring log.

- Model card and responsible AI considerations.



## Responsible AI and Limitations



- All project datasets are synthetic.

- Model predictions are not proof of customer misuse or fraud.

- A high-risk prediction must not automatically reject a refund.

- The model has relatively low recall and may miss genuine refund cases.

- Fairness results are preliminary and require further evaluation.

- Production deployment would require real-world validation, authentication, secure data handling, persistent session storage, and monitoring for model drift.



## Future Improvements



- Integrate a production LLM instead of the deterministic mock response generator.

- Add persistent conversation storage.

- Add authentication and role-based access control.

- Build a customer-care dashboard.

- Add automated model monitoring and drift detection.

- Evaluate on representative real-world data.



## Author



**Afsha**



AI/ML Portfolio Project



GitHub: \[afshadrana](https://github.com/afshadrana)

