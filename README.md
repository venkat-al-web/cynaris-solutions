# RetailSense Pvt Ltd — Cynaris AI/ML Internship

**Intern:** M.B. Venkat  
**Track:** AI / ML Intern (Intermediate Level · 4 Weeks · 4 Milestones)  
**Repository:** https://github.com/venkat-al-web/cynaris-solutions

---

## Folder Structure

| Folder | Milestone | Key Deliverables | Status |
| :--- | :--- | :--- | :--- |
| [`Week1_Dataset_Prep_Baseline/`](./Week1_Dataset_Prep_Baseline/) | **Week 1:** Dataset prep + baseline | 1-page summary PDF, `p102` + legacy EDA/baseline script, cleaned CSVs, metrics JSON, submission text | **Complete (97.0% baseline)** |
| [`Week2_Core_Model_Evaluated/`](./Week2_Core_Model_Evaluated/) | **Week 2:** Core model trained + evaluated | 2-page report PDF, 6-model benchmark script, versioned models (`v3.0.0`, `v3.1.0` + archived `v1/v2`), Model Card, 200-row evidence CSV, submission text | **PASS — 97.0% (>= 82% AC)** |

---

## Headline Results (`p102_product_reviews.csv` — Official 800 Train / 200 Holdout, Zero Rating Leakage)

- **Leakage Guard:** `rating` maps 100% deterministically to `sentiment` (`1–2`→`negative`, `3`→`neutral`, `4–5`→`positive`) and is **strictly excluded** from all features.
- **Primary Model (`v3.0.0`, L2 Logistic Regression, TF-IDF 1–2gram + category):** **97.0% accuracy (194/200)**, **Macro-F1 = 0.969**, **Weighted-F1 = 0.970** (`+15.0 pts` above the `82%` AC).
- **Naive Bayes (`v3.1.0`, 1–2gram):** **97.0% (194/200)**, Macro-F1 `0.969`.
- **Random Forest (25 trees):** **97.0% (194/200)** | **Decision Tree (d=8):** **95.0% (190/200)** | **Majority Dummy:** `49.0% (98/200)`.
- **Generalization Check:** Seen holdout texts (`n=100`): **96.0%** | **Unseen holdout texts (`n=100`): 98.0%**.
- **5-Fold CV (on 800 train):** `[95.6%, 96.9%, 94.4%, 98.1%, 98.8%]` → **mean 96.75%**.
- **Error Analysis:** All 6 holdout misclassifications (`R0812`, `R0911`, `R0922`, `R0961`, `R0985`, `R0992`) are contradictory text/rating pairs.

---

## Reproducibility
Both scripts use **only the Python standard library** (zero third-party installs):

```bash
python Week1_Dataset_Prep_Baseline/week1_eda_baseline.py
python Week2_Core_Model_Evaluated/week2_core_model.py
```
