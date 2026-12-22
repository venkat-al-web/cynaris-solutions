# Week 2 — Core Model Trained + Evaluated

- **Report PDF:** [`RetailSense_Week2_Report.pdf`](./RetailSense_Week2_Report.pdf) (2-page evaluation & AC audit report)
- **Full bundle (ZIP):** [`RetailSense_Week2_Package.zip`](./RetailSense_Week2_Package.zip)
- **Portal summary text:** [`RetailSense_Week2_Submission_Text.txt`](./RetailSense_Week2_Submission_Text.txt)
- **Reproducible script:** [`week2_core_model.py`](./week2_core_model.py) (pure Python stdlib)
- **Metrics output:** [`week2_metrics.json`](./week2_metrics.json)
- **Row-level working evidence (200 held-out reviews):** [`week2_heldout_200_predictions.csv`](./week2_heldout_200_predictions.csv)
- **Versioned model artifacts (`models/`):**
  - [`retailsense_model_v1.0.0.json`](./models/retailsense_model_v1.0.0.json) — 3-class sentiment (`61.0%` acc)
  - [`retailsense_model_v2.0.0.json`](./models/retailsense_model_v2.0.0.json) — binary `rating >= 4` proxy (`84.5%` acc\*)
  - [`MODEL_CARD.md`](./models/MODEL_CARD.md) — provenance, limitations & Week 3 remediation plan
