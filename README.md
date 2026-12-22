# RetailSense Pvt Ltd — Cynaris AI/ML Internship

**Intern:** M.B. Venkat  
**Track:** AI / ML Intern (Intermediate Level · 4 Weeks · 4 Milestones)  
**Repository:** https://github.com/venkat-al-web/cynaris-solutions

---

## Folder Structure

| Folder | Milestone | Key Deliverables | Status |
| :--- | :--- | :--- | :--- |
| [`Week1_Dataset_Prep_Baseline/`](./Week1_Dataset_Prep_Baseline/) | **Week 1:** Dataset prep + baseline | 1-page summary PDF, EDA & baseline script, cleaned CSVs, metrics JSON, submission text | Complete |
| [`Week2_Core_Model_Evaluated/`](./Week2_Core_Model_Evaluated/) | **Week 2:** Core model trained + evaluated | 2-page report PDF, core model script, versioned models (`v1.0.0`, `v2.0.0`), Model Card, 200-row evidence CSV, submission text | Complete |

---

## Headline Results Summary

### Week 1 — Clickstream Purchase Prediction Baseline (`800 train / 200 test`, stratified, `seed=42`)
- **Best Clean Baseline:** L2 Logistic Regression — **57.5% accuracy**, `F1 = 0.682`, `ROC-AUC = 0.531`
- **Data Quality Audit:** `search_query` has 266 missing values (26.6%); `purchase_made` and `label_purchased` agree only 51.9% (`p = 0.5497`); `aiml_test_cases.json` uses `user_device` (no `Tablet`), `session_mins`, and `prior_purchases` (absent from clickstream).

### Week 2 — Product Review Classification (`600 train / 200 held-out reviews`, stratified, `seed=42`)
- **Task A (`v1.0.0`, 3-class `sentiment`):** L2 Logistic Regression — **61.0% accuracy (122/200)**, 5-fold CV mean `60.4%` → **FAIL** vs `>= 82%` AC due to synthetic label independence (only 8 repeated templates, `chi2 = 9.58, p = 0.7925`; `rating` vs `sentiment` `p = 0.0525`).
- **Task C (`v2.0.0`, binary `rating >= 4`, excluding `rating`):** L2 Logistic Regression — **84.5% accuracy (169/200)**, 5-fold CV mean `84.25%` → **PASS\*** numerically, driven by the 84.25% class prevalence of 4–5★ reviews rather than text signal (`ROC-AUC = 0.486`).

---

## Reproducibility
Both scripts use **only the Python standard library** (no third-party installs required):

```bash
python Week1_Dataset_Prep_Baseline/week1_eda_baseline.py
python Week2_Core_Model_Evaluated/week2_core_model.py
```
