# Part F — API Testing and Monitoring Log



## 1. API Overview



The Swiggy Care Copilot application was exposed through FastAPI. Uvicorn was used as the ASGI server, and Swagger UI was used for interactive endpoint testing.



Base URL: `http://127.0.0.1:8000`



API documentation: `/docs`



## 2. Endpoint Testing Results



| Endpoint | Method | Purpose | Result |

|---|---|---|---|

| `/health` | GET | API health check | PASS |

| `/agent/chat` | POST | Customer care agent interaction | PASS |

| `/predict/refund/{order\_id}` | POST | Real-time refund-risk prediction | PASS |

| `/tools/order/{order\_id}` | GET | Retrieve order details | PASS |

| `/tickets/classify` | POST | Ticket classification | PASS |

| `/predict/batch` | POST | Batch refund-risk prediction using CSV | PASS |



All six endpoints returned successful responses during manual testing.



## 3. Real-Time Prediction Test



Test order: `ORD000266`



- Refund probability: 0.6867

- Risk level: HIGH

- Risk threshold: 0.20

- Model: Tuned XGBoost



The API successfully loaded the trained model and returned a prediction.



## 4. Customer Care Agent Test



Test message: "My order ORD000266 was very late. Will I get compensation?"



Observed results:



- Ticket category: refund\_status

- Classification confidence: 0.7611

- Actual delivery delay: 104 minutes

- Compensation eligibility: INR 100

- Policy reference: P01

- Refund risk: HIGH (68.67%)



The agent successfully called the order lookup, compensation and refund-risk tools and generated a response.



## 5. Ticket Classification Test



Input: "My payment was deducted but my order was not confirmed."



- Predicted category: payment\_failure

- Confidence: 0.9768



The NLP classification endpoint returned the expected category.



## 6. Batch Prediction Test



Input: `test\_orders.csv`



Output: `refund\_predictions.csv`



- Upload accepted successfully.

- Batch prediction completed.

- CSV response returned successfully.

- Downloaded output file verified.



## 7. Logging and Monitoring



Python logging was configured to write API request information to `logs/api.log`.



The middleware records HTTP method, endpoint path, response status and request duration. Exceptions are logged for troubleshooting.



Customer message contents are not included in request logs.



## 8. Limitations and Future Improvements



- Session memory is stored in application memory and is not persistent across restarts.

- Authentication and role-based access control are not implemented.

- The application currently uses synthetic project data.

- Production deployment would require persistent storage, monitoring, authentication, rate limiting and secure data handling.

- Model drift and prediction quality should be monitored using newly labelled data.



## 9. Conclusion



The six API endpoints were successfully tested using Swagger UI. The application supports real-time refund prediction, batch prediction, ticket classification and tool-assisted customer care responses.

