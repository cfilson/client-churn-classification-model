# Client Churn Risk Classification — Vantage Systems Group

A predictive analytics project built for Vantage Systems Group's Client Health Analytics Initiative. This model identifies which B2B SaaS clients are at risk of churning, enabling the Client Success team to intervene proactively rather than reactively.

**Course:** TIM 147 — Data Mining & Business Analytics, UC Santa Cruz  
**Role:** Churn Model Lead (Phase II)  
**Tools:** Python, Snowflake, scikit-learn, pandas, numpy, matplotlib, seaborn

---

## Business Context

Vantage Systems Group is a B2B SaaS company with 558 client accounts. The VP of Client Success, Nate Kowalski, had no systematic way to prioritize which accounts needed attention — his outreach team was reacting to red flags as they appeared with no way to properly identify and classify at-risk clients. The company lost several clients the prior year that leadership believes could have been saved with earlier intervention.

**Objective:** Build a classification model that allows Kowalski's team to identify and classify clients at risk of churning so intervention can happen before it's too late.

---

## Results

| Metric | Value |
|--------|-------|
| Accuracy | 96% (vs. 76.8% majority-class baseline) |
| F1 Score (Churned) | 0.92 |
| Precision | 0.92 |
| Recall | 0.92 |
| True Positives | 24 of 26 churned clients correctly identified |
| False Positives | 2 (minimal wasted outreach) |

The model scored all 430 active accounts and produced a risk-tiered outreach list. The highest-risk accounts were predominantly SMB clients, led by Dynamic Cincinnati Corp. at 64% churn probability.

---

## Approach

### Data
- **Source:** Snowflake data warehouse (Vantage Systems)
- **Population:** 558 accounts filtered to active/churned status (128 churned, 430 active)
- **Target variable:** `IS_CHURNED_NUM` — binary indicator (1 = churned, 0 = active)
- **Tables used:** ACCOUNTS, SUPPORT_TICKETS, ENGAGEMENT_SCORES, SERVICE_UTILIZATION, CONTRACTS

### Feature Engineering (20 features)

Engineered 20 features from 3 customer behavior data sources plus account attributes:

| Category | # Features | Details |
|----------|-----------|---------|
| Support Tickets | 3 | Total ticket count, % high-priority tickets (critical/high), avg resolution time in hours |
| Engagement Scores | 6 | Login frequency, feature adoption, support engagement, training completion, overall score + temporal trend |
| Service Utilization | 4 | Avg utilization %, hours used, hours rolled over, utilization % trend |
| Contracts & Attributes | 7 | Contract value, contract count, employee count, annual revenue, segment dummies (Core = reference) |

**Temporal trend engineering:** Two clients with the same engagement rate can be telling very different stories. Both could have a rate of 50%, but one could be trending toward more usage while another is trending toward less — which demonstrates a higher chance of churning. I computed per-account linear regression slopes (`np.polyfit`) over time for both overall engagement score and utilization percentage. 60% of accounts showed declining engagement trends, and 60% showed declining utilization.

**Segment encoding:** The categorical SEGMENT column (SMB, Growth, Core, Strategic) was one-hot encoded with `drop_first=True`, producing 3 binary dummy variables with Core as the reference category to avoid multicollinearity.

**Missing data:** ~25% of utilization and contract features had missing values (accounts without service contracts). Imputed with column medians to be resilient to outliers.

### Churn Rates by Segment

| Segment | Accounts | Churned | Churn Rate |
|---------|----------|---------|------------|
| SMB | 87 | 34 | 39.1% |
| Growth | 177 | 42 | 23.7% |
| Core | 222 | 42 | 18.9% |
| Strategic | 72 | 10 | 13.9% |

SMB clients churn at 39.1% — nearly **3x** the rate of Strategic accounts.

### Model Comparison

| Metric | Logistic Regression | Random Forest |
|--------|-------------------|---------------|
| F1 (mean CV) | 0.894 | **0.929** |
| F1 (std) | ±0.040 | ±0.042 |
| CV Fold Scores | 0.82, 0.92, 0.92, 0.88, 0.92 | 0.88, 1.00, 0.95, 0.90, 0.90 |
| Scaling | StandardScaler | None |

Both models evaluated using **5-fold stratified cross-validation** with **F1 score** as the primary metric. F1 balances precision and recall — critical when both missing at-risk clients and overwhelming the outreach team with false alarms carry real cost. A naive majority-class baseline achieves 76.8% accuracy while catching zero churned clients.

**Why Random Forest?** Logistic Regression assumes each feature has a constant, directional effect — it can only learn that more of something either increases or decreases churn risk. Random Forest builds hundreds of decision trees that split the data at different thresholds, capturing non-linear patterns like the U-shaped ticket volume relationship found in Phase I, where both very low and very high ticket counts signal churn risk but moderate volumes do not.

**StandardScaler** was applied to Logistic Regression only. It normalizes inputs to mean=0, std=1 using z-scores so learned weights aren't skewed by feature scale. Random Forest splits at thresholds and is unaffected by scale.

### Top Churn Drivers

1. **HIGH_PRIORITY_PCT (~30%)** — The percentage of critical/high-priority support tickets is by far the strongest predictor, suggesting unresolved product pain is the primary driver of client loss
2. **AVG_RESOLUTION_HOURS (~15%)** — It's not just that clients have critical tickets, but how long they take to resolve
3. **AVG_HOURS_USED (~13%) + AVG_HOURS_ROLLOVER (~8%)** — Clients paying for service hours but failing to use them signal disengagement
4. **TOTAL_CONTRACT_VALUE (~7%)** — Larger contracts correlate with utilization patterns
5. **OVERALL_ENGAGEMENT_SCORE_TREND (~6%) + UTILIZATION_PERCENT_TREND (~3%)** — Both temporal trends in the top 10, confirming that direction matters more than static values
6. **AVG_OVERALL_ENGAGEMENT, TICKET_COUNT, AVG_FEATURE_ADOPTION** — Lower individual importance but collectively reflect platform usage

Segment dummies and account attributes (employee count, annual revenue) did **not** rank in the top 10 — churn is driven by behavioral signals, not client characteristics.

**Multicollinearity caveat:** AVG_HOURS_USED, AVG_HOURS_ROLLOVER, and TOTAL_CONTRACT_VALUE are correlated (r > 0.70), inflating their individual importance. They collectively represent one signal: account size and utilization. Confirmed via correlation heatmap analysis.

---

## Prioritized High-Risk Accounts

| Risk Tier | Range |
|-----------|-------|
| Critical | > 85% |
| High | 60–85% |
| Medium | 30–60% |
| Low | < 30% |

| Account | Segment | Churn Prob. | Risk Tier |
|---------|---------|------------|-----------|
| Dynamic Cincinnati Corp. | SMB | 64% | High |
| Indianapolis Products Inc. | SMB | 58% | Medium |
| Dallas Supply | SMB | 51% | Medium |
| Denver Distribution Inc. | SMB | 34% | Medium |
| Dallas Distribution | SMB | 31% | Medium |

All top 5 are SMB — consistent with the 39.1% segment churn rate.

---

## Recommendations

1. **Prioritize High-Risk Outreach** — Begin immediate outreach to the 5 medium/high-risk accounts, starting with Dynamic Cincinnati Corp. (64%)
2. **Reduce Resolution Time on High-Priority Tickets** — The #1 churn driver. Faster resolution directly reduces risk
3. **Launch SMB Retention Program** — SMB churn at 39.1% is nearly 3x Strategic. Dedicated retention for this segment has highest impact
4. **Implement Automated Engagement Alerts** — 60% of accounts show declining engagement. Automated alerts when trends turn negative enable earlier intervention

---

## Limitations

- 3 utilization/contract features correlated at r > 0.70, inflating individual importance
- ~25% missing data in utilization and contract features — imputed with medians
- Model predicts lifetime churn probability, not within a specific time window
- Both models produced identical test-set confusion matrices

## Next Steps

- Add **time-windowed churn targets** (predict churn within last 3, 6, or 12 months)
- **Address multicollinearity** via feature combination or PCA
- **Integrate with LTV model** (teammate's work) for revenue-weighted prioritization
- Deploy **recurring scoring** with automated alerts

---

## Repository Structure

```
├── notebooks/
│   ├── Churn_Model.ipynb          # End-to-end churn pipeline (my work)
│   └── starter/                   # Provided analytics toolkit
│       ├── feature_engineering.ipynb
│       ├── modeling.ipynb
│       ├── evaluation.ipynb
│       ├── visualization.ipynb
│       ├── profiling.ipynb
│       ├── quality_checks.ipynb
│       ├── data_connection.ipynb
│       └── data_preview.ipynb
├── reports/
│   └── Phase_2_Report.pdf
├── .gitignore
└── README.md
```

**Note on starter notebooks:** The `starter/` directory contains a shared analytics toolkit provided for the course. All functions used in the churn model (`compute_trend`, `build_pipeline`, `cross_validate_classifier`, `encode_categoricals`, etc.) originate from this toolkit. My contribution was the analytical decisions: which features to engineer, which tables and columns to use, how to interpret results, and the business recommendations.

---

## How to Run

> **Note:** This project connects to a Snowflake data warehouse provisioned for TIM 147. The connection credentials are course-specific and the warehouse may not be available after the term ends.

1. Clone the repo
2. Install dependencies: `pip install pandas numpy scikit-learn matplotlib seaborn snowflake-connector-python`
3. Open `notebooks/Churn_Model.ipynb` in Jupyter
4. Update Snowflake credentials in the connection cell
5. Run all cells
