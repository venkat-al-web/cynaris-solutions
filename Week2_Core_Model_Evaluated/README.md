# Week 2 — Core Model Trained + Evaluated (Updated w/ `p102_product_reviews.csv`)

- **Result:** **PASS — 97.0% accuracy (194/200)**, **Macro-F1 = 0.969**, **Unseen text = 98.0%** (zero `rating` leakage)
- **2-Page Report PDF:** [`RetailSense_Week2_Report.pdf`](./RetailSense_Week2_Report.pdf)
- **Full bundle (ZIP):** [`RetailSense_Week2_Package.zip`](./RetailSense_Week2_Package.zip)
- **Portal summary text:** [`RetailSense_Week2_Submission_Text.txt`](./RetailSense_Week2_Submission_Text.txt)
- **Reproducible script:** [`week2_core_model.py`](./week2_core_model.py) (pure Python stdlib)
- **Metrics output:** [`week2_metrics.json`](./week2_metrics.json)
- **Row-level working evidence (200 official holdout reviews):** [`week2_heldout_200_predictions.csv`](./week2_heldout_200_predictions.csv)
- **Versioned model artifacts (`models/`):**
  - [`retailsense_model_v3.0.0_logreg.json`](./models/retailsense_model_v3.0.0_logreg.json) — **PRIMARY** (`97.0%` acc)
  - [`retailsense_model_v3.1.0_nb.json`](./models/retailsense_model_v3.1.0_nb.json) — Naive Bayes (`97.0%` acc)
  - [`retailsense_model_v2.0.0.json`](./models/retailsense_model_v2.0.0.json) — legacy `rating>=4` proxy (archived)
  - [`retailsense_model_v1.0.0.json`](./models/retailsense_model_v1.0.0.json) — legacy 8-template sentiment (superseded)
  - [`MODEL_CARD.md`](./models/MODEL_CARD.md) — full model registry & leakage audit
