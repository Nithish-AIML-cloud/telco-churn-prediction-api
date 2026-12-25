\# Telco Customer Churn Prediction API



Predicts whether a telecom customer is likely to leave.



\*\*Live demo:\*\* https://telco-churn-prediction-api-rclh.onrender.com/docs

(free instance: first request may take about a minute)



\## Tech stack

Python, pandas, scikit-learn, FastAPI, Docker, Render



\## Data

IBM Telco Customer Churn: 7,043 customers, about 26.5% churned.



\## Key findings

\- Month-to-month contracts churn at 42.7%, two-year contracts at 2.8%

\- Churned customers had shorter tenure and higher monthly charges



\## Model

Logistic Regression with balanced class weights, chosen over Random Forest

for higher cross-validation recall and simplicity.



| Test metric (churn class) | Score |

|---|---|

| Recall | 0.78 |

| Precision | 0.50 |

| F1 | 0.61 |

| Accuracy | 0.74 |



\## Run locally

```

docker build -t churn-api .

docker run --rm -p 8000:8000 churn-api

```

Then open http://localhost:8000/docs

