# RetailSense Pvt Ltd — Model Card (Updated with `p102_product_reviews.csv`)

## Model Registry (Full Evolution `v1.0.0` → `v3.1.0`)
| Version | Model ID | Dataset & Split | Features & Algorithm | Held-Out Acc (n=200) | Macro F1 | Wtd F1 | 5-Fold CV Mean | AC (`>= 82%`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`v3.0.0`** | `retailsense-p102-sentiment` | `p102_product_reviews.csv` (800 train / 200 official holdout) | TF-IDF 1–2gram + category, L2 Logistic Regression (**NO `rating`**) | **97.0%** (194/200) | **0.969** | **0.970** | **96.75%** | **PASS (PRIMARY)** |
| `v3.1.0` | `retailsense-p102-sentiment-nb` | `p102_product_reviews.csv` (800 train / 200 official holdout) | 1–2gram Multinomial Naive Bayes (`alpha=0.5`, **NO `rating`**) | **97.0%** (194/200) | **0.969** | **0.970** | **96.75%** | **PASS** |
| `v2.0.0` | `retailsense-review-satisfaction` | Legacy 800 reviews (600 / 200) | Binary `rating >= 4` proxy (archived) | 84.5%* | 0.458 | 0.774 | 84.25% | ARCHIVED |
| `v1.0.0` | `retailsense-review-sentiment` | Legacy 800 reviews (600 / 200) | 3-class sentiment (8 random templates) | 61.0% | 0.268 | 0.469 | 60.37% | SUPERSEDED |

## Leakage Guard & Generalization
- In `p102_product_reviews.csv`, `rating` maps **100% deterministically** to `sentiment` (`1–2`→`negative`, `3`→`neutral`, `4–5`→`positive`). It is **strictly excluded** from all feature sets.
- Exact verbatim text check on the 200 holdout reviews:
  - Seen in train (`n=100`): **96.0%** accuracy
  - **Unseen in train (`n=100`): 98.0%** accuracy
- All 6 holdout misclassifications (`R0812`, `R0911`, `R0922`, `R0961`, `R0985`, `R0992`) are contradictory text/rating pairs (e.g., 1–2★ labeled reviews saying `"excellent, works perfectly"` or `"great, family loves it"`).
