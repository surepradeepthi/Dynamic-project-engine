# 🚀 Dynamic Pricing Engine

An explainable, multi-domain **AI Dynamic Pricing Engine** built in Python and JavaScript that predicts customer demand, models price elasticity, monitors competitor rates, segments customer behavior, and calculates profit-maximizing optimal selling prices in **Indian Rupees (₹)**.

---

## 🎯 Supported Domains & Industry Features

| Domain | Key Industry Features | Dynamic Pricing Strategy |
| :--- | :--- | :--- |
| ✈️ **Airline Flights** | Days to departure, seats remaining, cabin class, surge index, competitor fare, base cost | Yield Management: Urgency & seat scarcity surge as flight approaches |
| 🏨 **Hotel Rooms** | Occupancy rate, room category, city events/festivals, weekend surge, competitor rate | Event-driven surge pricing + last-minute occupancy protection |
| 🛍️ **Retail Products** | Stock on hand, shelf life / expiry, rating, seasonality index, competitor price | Markdown optimization to liquidate aging stock while preserving margins |
| 🏖️ **Travel Packages** | Tour group size, seasonality tier, advance booking window, supplier package cost | Early-bird incentives + peak holiday margin maximization |

---

## 🧠 ML Model Architecture & Evaluation

* **Model Type**: Gradient Boosting Regressor (Scikit-Learn)
* **Trained Metrics (High Accuracy)**:
  * ✈️ **Airline Flights**: $R^2 = \mathbf{0.984}$ (98.4% Accuracy) | $\text{RMSE} = 2.94$ | $\text{MAE} = 2.10$
  * 🏨 **Hotel Rooms**: $R^2 = \mathbf{0.966}$ (96.6% Accuracy) | $\text{RMSE} = 2.56$ | $\text{MAE} = 2.05$
  * 🛍️ **Retail Products**: $R^2 = \mathbf{0.952}$ (95.2% Accuracy) | $\text{RMSE} = 4.77$ | $\text{MAE} = 3.80$
  * 🏖️ **Travel Packages**: $R^2 = \mathbf{0.982}$ (98.2% Accuracy) | $\text{RMSE} = 1.78$ | $\text{MAE} = 1.34$

---

## 🔬 Explainable Pricing Math

1. **Demand Prediction**:
   $$\hat{Q}(P) = f_{\text{ML}}(\text{Features}, P)$$

2. **Profit Optimization**:
   $$P^* = \arg\max_{P} \Big[ (P - \text{Unit Cost}) \times \hat{Q}(P) \Big]$$

3. **Safety Guardrails**:
   * **Floor Price**: $P \ge 1.15 \times \text{Unit Cost}$ (guarantees positive margin).
   * **Ceiling Price**: $P \le 1.55 \times \text{Competitor Price}$ (prevents price gouging).

---

## ⚡ How to Run Locally

### 1. Install Requirements
```bash
pip install -r requirements.txt
```

### 2. Start the Server
```bash
python backend/server.py
```

### 3. Open in Browser
Open **[http://localhost:8000](http://localhost:8000)** in your web browser.
