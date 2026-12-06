# API demonstration: recorded requests and responses

Recorded 2026-12-06 17:31 UTC against `http://127.0.0.1:8765` (`python run.py serve`, then `python -m app.record_demo`). The service had loaded `models/churn_model.joblib` once at startup.

## Service description

`GET /` -> **HTTP 200**

Response:
```json
{
 "service": "Customer churn prioritisation API",
 "model_version": "1.2.0",
 "endpoints": {
  "GET /health": "service and model status",
  "POST /predict": "score one customer",
  "POST /predict/batch": "score and rank up to 1,000 customers",
  "GET /docs": "interactive documentation"
 },
 "note": "Scores rank customers for retention review; they do not show that outreach prevents churn."
}
```

## Health check

`GET /health` -> **HTTP 200**

Response:
```json
{
 "status": "ok",
 "model_loaded": true,
 "model_name": "logreg_l1",
 "model_version": "1.2.0",
 "threshold": 0.37320123964021956
}
```

## Valid input 1

`POST /predict` -> **HTTP 200**

Request body:
```json
{
 "customerID": "1452-KIOVK",
 "gender": "Male",
 "SeniorCitizen": 0,
 "Partner": "No",
 "Dependents": "Yes",
 "tenure": 22,
 "PhoneService": "Yes",
 "MultipleLines": "Yes",
 "InternetService": "Fiber optic",
 "OnlineSecurity": "No",
 "OnlineBackup": "Yes",
 "DeviceProtection": "No",
 "TechSupport": "No",
 "StreamingTV": "Yes",
 "StreamingMovies": "No",
 "Contract": "Month-to-month",
 "PaperlessBilling": "Yes",
 "PaymentMethod": "Credit card (automatic)",
 "MonthlyCharges": 89.1,
 "TotalCharges": 1949.4
}
```

Response:
```json
{
 "customerID": "1452-KIOVK",
 "churn_risk": 0.464668,
 "flagged": true,
 "priority_indicator": 41.4019,
 "threshold": 0.37320123964021956,
 "model_version": "1.2.0",
 "explanation": [
  {
   "group": "Services & monthly charges",
   "direction": "raises risk",
   "log_odds_contribution": 0.9902
  },
  {
   "group": "Contract",
   "direction": "raises risk",
   "log_odds_contribution": 0.4513
  },
  {
   "group": "Customer profile",
   "direction": "lowers risk",
   "log_odds_contribution": -0.1323
  },
  {
   "group": "Tenure",
   "direction": "raises risk",
   "log_odds_contribution": 0.0974
  },
  {
   "group": "Payment & billing",
   "direction": "raises risk",
   "log_odds_contribution": 0.0208
  }
 ]
}
```

## Valid input 2

`POST /predict` -> **HTTP 200**

Request body:
```json
{
 "customerID": "6713-OKOMC",
 "gender": "Female",
 "SeniorCitizen": 0,
 "Partner": "No",
 "Dependents": "No",
 "tenure": 10,
 "PhoneService": "No",
 "MultipleLines": "No phone service",
 "InternetService": "DSL",
 "OnlineSecurity": "Yes",
 "OnlineBackup": "No",
 "DeviceProtection": "No",
 "TechSupport": "No",
 "StreamingTV": "No",
 "StreamingMovies": "No",
 "Contract": "Month-to-month",
 "PaperlessBilling": "No",
 "PaymentMethod": "Mailed check",
 "MonthlyCharges": 29.75,
 "TotalCharges": 301.9
}
```

Response:
```json
{
 "customerID": "6713-OKOMC",
 "churn_risk": 0.276999,
 "flagged": false,
 "priority_indicator": 8.2407,
 "threshold": 0.37320123964021956,
 "model_version": "1.2.0",
 "explanation": [
  {
   "group": "Tenure",
   "direction": "raises risk",
   "log_odds_contribution": 0.8548
  },
  {
   "group": "Contract",
   "direction": "raises risk",
   "log_odds_contribution": 0.4513
  },
  {
   "group": "Services & monthly charges",
   "direction": "lowers risk",
   "log_odds_contribution": -0.3979
  },
  {
   "group": "Payment & billing",
   "direction": "lowers risk",
   "log_odds_contribution": -0.3154
  },
  {
   "group": "Customer profile",
   "direction": "raises risk",
   "log_odds_contribution": 0.0167
  }
 ]
}
```

## Valid input 3

`POST /predict` -> **HTTP 200**

Request body:
```json
{
 "customerID": "6388-TABGU",
 "gender": "Male",
 "SeniorCitizen": 0,
 "Partner": "No",
 "Dependents": "Yes",
 "tenure": 62,
 "PhoneService": "Yes",
 "MultipleLines": "No",
 "InternetService": "DSL",
 "OnlineSecurity": "Yes",
 "OnlineBackup": "Yes",
 "DeviceProtection": "No",
 "TechSupport": "No",
 "StreamingTV": "No",
 "StreamingMovies": "No",
 "Contract": "One year",
 "PaperlessBilling": "No",
 "PaymentMethod": "Bank transfer (automatic)",
 "MonthlyCharges": 56.15,
 "TotalCharges": 3487.95
}
```

Response:
```json
{
 "customerID": "6388-TABGU",
 "churn_risk": 0.020069,
 "flagged": false,
 "priority_indicator": 1.1269,
 "threshold": 0.37320123964021956,
 "model_version": "1.2.0",
 "explanation": [
  {
   "group": "Tenure",
   "direction": "lowers risk",
   "log_odds_contribution": -0.8251
  },
  {
   "group": "Services & monthly charges",
   "direction": "lowers risk",
   "log_odds_contribution": -0.788
  },
  {
   "group": "Payment & billing",
   "direction": "lowers risk",
   "log_odds_contribution": -0.3154
  },
  {
   "group": "Contract",
   "direction": "lowers risk",
   "log_odds_contribution": -0.2586
  },
  {
   "group": "Customer profile",
   "direction": "lowers risk",
   "log_odds_contribution": -0.1323
  }
 ]
}
```

## Invalid input (unknown contract, negative tenure, internet add-ons inconsistent with no internet)

`POST /predict` -> **HTTP 422**

Request body:
```json
{
 "customerID": "DEMO-INVALID",
 "gender": "Male",
 "SeniorCitizen": 0,
 "Partner": "No",
 "Dependents": "Yes",
 "tenure": -3,
 "PhoneService": "Yes",
 "MultipleLines": "Yes",
 "InternetService": "No",
 "OnlineSecurity": "No",
 "OnlineBackup": "Yes",
 "DeviceProtection": "No",
 "TechSupport": "No",
 "StreamingTV": "Yes",
 "StreamingMovies": "No",
 "Contract": "Weekly",
 "PaperlessBilling": "Yes",
 "PaymentMethod": "Credit card (automatic)",
 "MonthlyCharges": 89.1,
 "TotalCharges": 1949.4
}
```

Response:
```json
{
 "detail": {
  "error": "invalid input",
  "issues": [
   "'Contract' has invalid value 'Weekly'; allowed: ['Month-to-month', 'One year', 'Two year']",
   "'tenure' must be a whole number of months >= 0",
   "'OnlineSecurity' must be 'No internet service' exactly when InternetService is 'No'",
   "'OnlineBackup' must be 'No internet service' exactly when InternetService is 'No'",
   "'DeviceProtection' must be 'No internet service' exactly when InternetService is 'No'",
   "'TechSupport' must be 'No internet service' exactly when InternetService is 'No'",
   "'StreamingTV' must be 'No internet service' exactly when InternetService is 'No'",
   "'StreamingMovies' must be 'No internet service' exactly when InternetService is 'No'"
  ]
 }
}
```

## Batch ranking (extension)

`POST /predict/batch` -> **HTTP 200**

Request body:
```json
{
 "customers": [
  {
   "customerID": "1452-KIOVK",
   "gender": "Male",
   "SeniorCitizen": 0,
   "Partner": "No",
   "Dependents": "Yes",
   "tenure": 22,
   "PhoneService": "Yes",
   "MultipleLines": "Yes",
   "InternetService": "Fiber optic",
   "OnlineSecurity": "No",
   "OnlineBackup": "Yes",
   "DeviceProtection": "No",
   "TechSupport": "No",
   "StreamingTV": "Yes",
   "StreamingMovies": "No",
   "Contract": "Month-to-month",
   "PaperlessBilling": "Yes",
   "PaymentMethod": "Credit card (automatic)",
   "MonthlyCharges": 89.1,
   "TotalCharges": 1949.4
  },
  {
   "customerID": "6713-OKOMC",
   "gender": "Female",
   "SeniorCitizen": 0,
   "Partner": "No",
   "Dependents": "No",
   "tenure": 10,
   "PhoneService": "No",
   "MultipleLines": "No phone service",
   "InternetService": "DSL",
   "OnlineSecurity": "Yes",
   "OnlineBackup": "No",
   "DeviceProtection": "No",
   "TechSupport": "No",
   "StreamingTV": "No",
   "StreamingMovies": "No",
   "Contract": "Month-to-month",
   "PaperlessBilling": "No",
   "PaymentMethod": "Mailed check",
   "MonthlyCharges": 29.75,
   "TotalCharges": 301.9
  },
  {
   "customerID": "6388-TABGU",
   "gender": "Male",
   "SeniorCitizen": 0,
   "Partner": "No",
   "Dependents": "Yes",
   "tenure": 62,
   "PhoneService": "Yes",
   "MultipleLines": "No",
   "InternetService": "DSL",
   "OnlineSecurity": "Yes",
   "OnlineBackup": "Yes",
   "DeviceProtection": "No",
   "TechSupport": "No",
   "StreamingTV": "No",
   "StreamingMovies": "No",
   "Contract": "One year",
   "PaperlessBilling": "No",
   "PaymentMethod": "Bank transfer (automatic)",
   "MonthlyCharges": 56.15,
   "TotalCharges": 3487.95
  }
 ],
 "rank_by": "priority",
 "capacity": 2
}
```

Response:
```json
{
 "model_version": "1.2.0",
 "threshold": 0.37320123964021956,
 "rank_by": "priority",
 "n_scored": 3,
 "n_flagged": 1,
 "predictions": [
  {
   "customerID": "1452-KIOVK",
   "churn_risk": 0.464668,
   "flagged": true,
   "priority_indicator": 41.4019
  },
  {
   "customerID": "6713-OKOMC",
   "churn_risk": 0.276999,
   "flagged": false,
   "priority_indicator": 8.2407
  }
 ]
}
```
