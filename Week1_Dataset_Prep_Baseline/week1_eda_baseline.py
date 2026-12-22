"""
RetailSense Pvt Ltd — Week 1: Dataset Prep, EDA, Cleaning & Baseline Models
Zero external dependencies (pure Python stdlib) for full reproducibility anywhere.
"""
import csv
import json
import math
import random
import statistics
import collections
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"


# ---------- Minimal Statistical & ML Utilities ----------

def gamma_q(a, x):
    """Regularized upper incomplete gamma function Q(a, x) for chi-square p-values."""
    if x < 0 or a <= 0:
        return 1.0
    if x == 0:
        return 1.0
    gln = math.lgamma(a)
    if x < a + 1.0:
        ap = a
        s = 1.0 / a
        delta = s
        for _ in range(200):
            ap += 1.0
            delta *= x / ap
            s += delta
            if abs(delta) < abs(s) * 1e-12:
                break
        p = s * math.exp(-x + a * math.log(x) - gln)
        return max(0.0, min(1.0, 1.0 - p))
    else:
        b = x + 1.0 - a
        c = 1.0 / 1e-30
        d = 1.0 / b if abs(b) > 1e-30 else 1e30
        h = d
        for i in range(1, 200):
            an = -i * (i - a)
            b += 2.0
            d = an * d + b
            if abs(d) < 1e-30:
                d = 1e-30
            c = b + an / c
            if abs(c) < 1e-30:
                c = 1e-30
            d = 1.0 / d
            delta = d * c
            h *= delta
            if abs(delta - 1.0) < 1e-12:
                break
        return max(0.0, min(1.0, math.exp(-x + a * math.log(x) - gln) * h))


def chi_square_independence(pairs):
    """Compute chi-square statistic, df, and p-value from list of (x, y) tuples."""
    counts = collections.Counter(pairs)
    xs = sorted(set(x for x, _ in pairs))
    ys = sorted(set(y for _, y in pairs))
    n = len(pairs)
    rx = {x: sum(counts[(x, y)] for y in ys) for x in xs}
    cy = {y: sum(counts[(x, y)] for x in xs) for y in ys}
    chi2 = 0.0
    for x in xs:
        for y in ys:
            exp = rx[x] * cy[y] / n
            if exp > 0:
                obs = counts[(x, y)]
                chi2 += (obs - exp) ** 2 / exp
    df = max(1, (len(xs) - 1) * (len(ys) - 1))
    pval = gamma_q(df / 2.0, chi2 / 2.0)
    return round(chi2, 4), df, round(pval, 4)


def stratified_split(rows, labels, test_frac=0.2, seed=42):
    rng = random.Random(seed)
    by_cls = collections.defaultdict(list)
    for i, lbl in enumerate(labels):
        by_cls[lbl].append(i)
    train_idx, test_idx = [], []
    for lbl in sorted(by_cls.keys()):
        idxs = list(by_cls[lbl])
        rng.shuffle(idxs)
        n_test = max(1, int(round(len(idxs) * test_frac)))
        test_idx.extend(idxs[:n_test])
        train_idx.extend(idxs[n_test:])
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return train_idx, test_idx


def sigmoid(z):
    if z >= 0:
        ez = math.exp(-min(z, 60.0))
        return 1.0 / (1.0 + ez)
    else:
        ez = math.exp(max(z, -60.0))
        return ez / (1.0 + ez)


def fit_logistic_binary(X, y, lr=0.1, l2=0.1, epochs=350):
    n = len(X)
    d = len(X[0])
    w = [0.0] * d
    b = 0.0
    for _ in range(epochs):
        gw = [0.0] * d
        gb = 0.0
        for xi, yi in zip(X, y):
            p = sigmoid(sum(wj * xj for wj, xj in zip(w, xi)) + b)
            err = p - yi
            gb += err
            for j in range(d):
                if xi[j] != 0.0:
                    gw[j] += err * xi[j]
        inv_n = 1.0 / n
        for j in range(d):
            w[j] -= lr * (gw[j] * inv_n + l2 * w[j] * inv_n)
        b -= lr * gb * inv_n
    return w, b


def predict_proba_logistic(X, w, b):
    return [sigmoid(sum(wj * xj for wj, xj in zip(w, xi)) + b) for xi in X]


def gini(y):
    n = len(y)
    if n == 0:
        return 0.0
    c = collections.Counter(y)
    return 1.0 - sum((v / n) ** 2 for v in c.values())


class DecisionTree:
    def __init__(self, max_depth=5, min_samples_leaf=5, min_samples_split=10):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.min_samples_split = min_samples_split
        self.tree = None
        self.classes = []

    def _build(self, X, y, depth):
        counts = collections.Counter(y)
        n = len(y)
        probs = {c: counts.get(c, 0) / n for c in self.classes}
        pred = max(self.classes, key=lambda c: (counts.get(c, 0), c))
        if depth >= self.max_depth or n < self.min_samples_split or len(counts) <= 1:
            return {"leaf": True, "pred": pred, "probs": probs}

        d = len(X[0])
        base_g = gini(y)
        best_gain = 1e-9
        best_feat = None
        best_thr = None

        for j in range(d):
            vals = sorted(set(row[j] for row in X))
            if len(vals) <= 1:
                continue
            if len(vals) > 12:
                step = len(vals) / 10.0
                cands = [vals[int(k * step)] for k in range(1, 10)]
            else:
                cands = [(vals[k] + vals[k + 1]) / 2.0 for k in range(len(vals) - 1)]
            for thr in cands:
                ly, ry = [], []
                for row, yi in zip(X, y):
                    (ly if row[j] <= thr else ry).append(yi)
                if len(ly) < self.min_samples_leaf or len(ry) < self.min_samples_leaf:
                    continue
                g = (len(ly) / n) * gini(ly) + (len(ry) / n) * gini(ry)
                gain = base_g - g
                if gain > best_gain:
                    best_gain = gain
                    best_feat = j
                    best_thr = thr

        if best_feat is None:
            return {"leaf": True, "pred": pred, "probs": probs}

        lX, ly, rX, ry = [], [], [], []
        for row, yi in zip(X, y):
            if row[best_feat] <= best_thr:
                lX.append(row); ly.append(yi)
            else:
                rX.append(row); ry.append(yi)
        return {
            "leaf": False,
            "feat": best_feat,
            "thr": best_thr,
            "left": self._build(lX, ly, depth + 1),
            "right": self._build(rX, ry, depth + 1),
        }

    def fit(self, X, y):
        self.classes = sorted(set(y))
        self.tree = self._build(X, y, 0)
        return self

    def _pred_one(self, node, x):
        while not node["leaf"]:
            node = node["left"] if x[node["feat"]] <= node["thr"] else node["right"]
        return node["pred"], node["probs"]

    def predict(self, X):
        return [self._pred_one(self.tree, x)[0] for x in X]

    def predict_proba(self, X):
        return [self._pred_one(self.tree, x)[1] for x in X]


def binary_metrics(y_true, y_pred, y_prob):
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
    n = len(y_true)
    acc = (tp + tn) / n
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    # ROC-AUC via Mann-Whitney U
    pos = [p for p, yt in zip(y_prob, y_true) if yt == 1]
    neg = [p for p, yt in zip(y_prob, y_true) if yt == 0]
    if pos and neg:
        wins = 0.0
        for p in pos:
            for q in neg:
                if p > q:
                    wins += 1.0
                elif p == q:
                    wins += 0.5
        auc = wins / (len(pos) * len(neg))
    else:
        auc = 0.5
    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "roc_auc": round(auc, 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def preprocess_clickstream(train_rows, test_rows, include_leaky=False):
    num_cols = ["product_views", "add_to_cart", "session_duration_mins",
                "return_visitor", "discount_applied", "recommendation_clicked",
                "has_search", "month", "is_weekend", "cart_per_view"]
    if include_leaky:
        num_cols = num_cols + ["purchase_made", "order_value_inr"]
    cat_cols = ["city", "device", "category", "search_query_clean"]

    means, stds = {}, {}
    for c in num_cols:
        vals = [float(r[c]) for r in train_rows]
        m = statistics.mean(vals)
        s = statistics.stdev(vals) if len(vals) > 1 else 1.0
        means[c] = m
        stds[c] = s if s > 1e-9 else 1.0

    cats = {c: sorted(set(r[c] for r in train_rows)) for c in cat_cols}
    feature_names = list(num_cols)
    for c in cat_cols:
        for v in cats[c]:
            feature_names.append(f"{c}={v}")

    def transform(rows):
        out = []
        for r in rows:
            vec = [(float(r[c]) - means[c]) / stds[c] for c in num_cols]
            for c in cat_cols:
                val = r[c]
                for v in cats[c]:
                    vec.append(1.0 if val == v else 0.0)
            out.append(vec)
        return out

    return transform(train_rows), transform(test_rows), feature_names, (means, stds, cats)


def main():
    clicks = list(csv.DictReader(open(DATA_DIR / "aiml_ecommerce_clickstream.csv", encoding="utf-8")))
    reviews = list(csv.DictReader(open(DATA_DIR / "aiml_product_reviews.csv", encoding="utf-8")))
    tests = json.load(open(DATA_DIR / "aiml_test_cases.json", encoding="utf-8"))

    # --- 1. Cleaning & Feature Engineering ---
    cleaned_clicks = []
    for r in clicks:
        row = dict(r)
        sq = row["search_query"].strip()
        row["has_search"] = "0" if sq == "" else "1"
        row["search_query_clean"] = "no_search" if sq == "" else sq
        dt = datetime.strptime(row["date"], "%Y-%m-%d")
        row["month"] = str(dt.month)
        row["is_weekend"] = "1" if dt.weekday() >= 5 else "0"
        pv = float(row["product_views"])
        atc = float(row["add_to_cart"])
        row["cart_per_view"] = f"{(atc / pv) if pv > 0 else 0.0:.4f}"
        cleaned_clicks.append(row)

    cleaned_reviews = []
    for r in reviews:
        row = dict(r)
        row["review_text_clean"] = row["review_text"].strip().lower()
        row["is_high_rating"] = "1" if int(row["rating"]) >= 4 else "0"
        row["is_positive_sentiment"] = "1" if row["sentiment"] == "positive" else "0"
        cleaned_reviews.append(row)

    # Write cleaned CSVs
    with open(DATA_DIR / "clickstream_cleaned.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cleaned_clicks[0].keys()))
        w.writeheader()
        w.writerows(cleaned_clicks)

    with open(DATA_DIR / "reviews_cleaned.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cleaned_reviews[0].keys()))
        w.writeheader()
        w.writerows(cleaned_reviews)

    # --- 2. EDA & Data Quality Audit ---
    pm_vs_lp = collections.Counter((r["purchase_made"], r["label_purchased"]) for r in clicks)
    chi2_pm, df_pm, p_pm = chi_square_independence([(r["purchase_made"], r["label_purchased"]) for r in clicks])
    chi2_dev, df_dev, p_dev = chi_square_independence([(r["device"], r["label_purchased"]) for r in clicks])
    chi2_cat, df_cat, p_cat = chi_square_independence([(r["category"], r["label_purchased"]) for r in clicks])
    chi2_disc, df_disc, p_disc = chi_square_independence([(r["discount_applied"], r["label_purchased"]) for r in clicks])
    chi2_ret, df_ret, p_ret = chi_square_independence([(r["return_visitor"], r["label_purchased"]) for r in clicks])
    chi2_rec, df_rec, p_rec = chi_square_independence([(r["recommendation_clicked"], r["label_purchased"]) for r in clicks])

    chi2_rs, df_rs, p_rs = chi_square_independence([(r["rating"], r["sentiment"]) for r in reviews])
    chi2_ts, df_ts, p_ts = chi_square_independence([(r["review_text"], r["sentiment"]) for r in reviews])

    # Prior purchases per user in clickstream (sorted chronologically)
    user_history = collections.defaultdict(list)
    for r in sorted(clicks, key=lambda x: (x["date"], x["session_id"])):
        user_history[r["user_id"]].append(int(r["purchase_made"]))
    max_repeat_sessions = max(len(v) for v in user_history.values())
    users_with_repeats = sum(1 for v in user_history.values() if len(v) > 1)

    # --- 3. Stratified Split (80/20 on Clickstream) & Baseline Models ---
    y_all = [int(r["label_purchased"]) for r in cleaned_clicks]
    tr_idx, te_idx = stratified_split(cleaned_clicks, y_all, test_frac=0.2, seed=42)
    train_rows = [cleaned_clicks[i] for i in tr_idx]
    test_rows = [cleaned_clicks[i] for i in te_idx]
    y_train = [y_all[i] for i in tr_idx]
    y_test = [y_all[i] for i in te_idx]

    X_train, X_test, feat_names, _ = preprocess_clickstream(train_rows, test_rows, include_leaky=False)

    # Majority baseline
    maj_cls = 1 if sum(y_train) >= len(y_train) / 2 else 0
    maj_prob = sum(y_train) / len(y_train)
    res_majority = binary_metrics(y_test, [maj_cls] * len(y_test), [maj_prob] * len(y_test))

    # Logistic Regression baseline
    w_lr, b_lr = fit_logistic_binary(X_train, y_train, lr=0.1, l2=1.0, epochs=400)
    probs_lr = predict_proba_logistic(X_test, w_lr, b_lr)
    preds_lr = [1 if p >= 0.5 else 0 for p in probs_lr]
    res_lr = binary_metrics(y_test, preds_lr, probs_lr)

    # Decision Tree baseline
    dt = DecisionTree(max_depth=5, min_samples_leaf=5, min_samples_split=10).fit(X_train, y_train)
    preds_dt = dt.predict(X_test)
    probs_dt = [p.get(1, 0.0) for p in dt.predict_proba(X_test)]
    res_dt = binary_metrics(y_test, preds_dt, probs_dt)

    # Leakage sanity check (Logistic Regression WITH purchase_made & order_value_inr)
    X_tr_lk, X_te_lk, _, _ = preprocess_clickstream(train_rows, test_rows, include_leaky=True)
    w_lk, b_lk = fit_logistic_binary(X_tr_lk, y_train, lr=0.1, l2=1.0, epochs=400)
    probs_lk = predict_proba_logistic(X_te_lk, w_lk, b_lk)
    preds_lk = [1 if p >= 0.5 else 0 for p in probs_lk]
    res_lr_leaky = binary_metrics(y_test, preds_lk, probs_lk)

    # --- 4. Schema-aligned Baseline on JSON Test Suite (EC-TC-001..050) ---
    # Available overlapping features: category, device (mapped from user_device), session_duration_mins (from session_mins)
    tc_cats = sorted(set(r["category"] for r in cleaned_clicks))
    tc_devs = sorted(set(r["device"] for r in cleaned_clicks))
    sm_vals = [float(r["session_duration_mins"]) for r in cleaned_clicks]
    sm_mean, sm_std = statistics.mean(sm_vals), statistics.stdev(sm_vals)

    def encode_tc_row(category, device, session_mins):
        vec = [(float(session_mins) - sm_mean) / sm_std]
        vec += [1.0 if category == c else 0.0 for c in tc_cats]
        vec += [1.0 if device == d else 0.0 for d in tc_devs]
        return vec

    X_tc_train = [encode_tc_row(r["category"], r["device"], r["session_duration_mins"]) for r in cleaned_clicks]
    y_tc_train = [int(r["label_purchased"]) for r in cleaned_clicks]
    X_tc_test = [encode_tc_row(t["input"]["category"], t["input"]["user_device"], t["input"]["session_mins"]) for t in tests]
    y_tc_test = [int(t["expected_label"]) for t in tests]
    w_tc, b_tc = fit_logistic_binary(X_tc_train, y_tc_train, lr=0.1, l2=1.0, epochs=400)
    p_tc = predict_proba_logistic(X_tc_test, w_tc, b_tc)
    pred_tc = [1 if p >= 0.5 else 0 for p in p_tc]
    res_tc = binary_metrics(y_tc_test, pred_tc, p_tc)

    # Top Logistic Regression weights
    top_feats = sorted(zip(feat_names, w_lr), key=lambda kv: abs(kv[1]), reverse=True)[:8]

    summary = {
        "clickstream_eda": {
            "rows": len(clicks),
            "cols": len(clicks[0]),
            "unique_sessions": len(set(r["session_id"] for r in clicks)),
            "unique_users": len(set(r["user_id"] for r in clicks)),
            "users_with_multiple_sessions": users_with_repeats,
            "max_sessions_per_user": max_repeat_sessions,
            "date_range": [min(r["date"] for r in clicks), max(r["date"] for r in clicks)],
            "missing_search_query": sum(1 for r in clicks if r["search_query"].strip() == ""),
            "missing_search_query_pct": round(100.0 * sum(1 for r in clicks if r["search_query"].strip() == "") / len(clicks), 1),
            "device_counts": dict(collections.Counter(r["device"] for r in clicks)),
            "cities_count": len(set(r["city"] for r in clicks)),
            "categories_count": len(set(r["category"] for r in clicks)),
            "label_purchased_counts": dict(collections.Counter(r["label_purchased"] for r in clicks)),
            "purchase_made_counts": dict(collections.Counter(r["purchase_made"] for r in clicks)),
            "purchase_vs_label_agreement_pct": round(100.0 * (pm_vs_lp[("1","1")] + pm_vs_lp[("0","0")]) / len(clicks), 1),
            "purchase_vs_label_crosstab": {f"{k[0]}_{k[1]}": v for k, v in sorted(pm_vs_lp.items())},
            "pm0_order_val_gt0": sum(1 for r in clicks if r["purchase_made"] == "0" and float(r["order_value_inr"]) > 0),
            "pm1_order_val_eq0": sum(1 for r in clicks if r["purchase_made"] == "1" and float(r["order_value_inr"]) == 0),
            "numeric_stats": {
                col: {
                    "min": round(min(float(r[col]) for r in clicks), 2),
                    "max": round(max(float(r[col]) for r in clicks), 2),
                    "mean": round(statistics.mean(float(r[col]) for r in clicks), 2),
                    "std": round(statistics.stdev(float(r[col]) for r in clicks), 2),
                }
                for col in ["product_views", "add_to_cart", "order_value_inr", "session_duration_mins"]
            },
            "chi2_tests_vs_label_purchased": {
                "purchase_made": {"chi2": chi2_pm, "df": df_pm, "p_value": p_pm},
                "device": {"chi2": chi2_dev, "df": df_dev, "p_value": p_dev},
                "category": {"chi2": chi2_cat, "df": df_cat, "p_value": p_cat},
                "discount_applied": {"chi2": chi2_disc, "df": df_disc, "p_value": p_disc},
                "return_visitor": {"chi2": chi2_ret, "df": df_ret, "p_value": p_ret},
                "recommendation_clicked": {"chi2": chi2_rec, "df": df_rec, "p_value": p_rec},
            },
        },
        "reviews_eda": {
            "rows": len(reviews),
            "cols": len(reviews[0]),
            "unique_reviews": len(set(r["review_id"] for r in reviews)),
            "unique_products": len(set(r["product_id"] for r in reviews)),
            "missing_values": sum(1 for r in reviews for v in r.values() if v.strip() == ""),
            "date_range": [min(r["review_date"] for r in reviews), max(r["review_date"] for r in reviews)],
            "rating_counts": dict(sorted(collections.Counter(r["rating"] for r in reviews).items())),
            "high_rating_ge4_pct": round(100.0 * sum(1 for r in reviews if int(r["rating"]) >= 4) / len(reviews), 2),
            "sentiment_counts": dict(collections.Counter(r["sentiment"] for r in reviews)),
            "unique_review_texts": len(set(r["review_text"] for r in reviews)),
            "chi2_rating_vs_sentiment": {"chi2": chi2_rs, "df": df_rs, "p_value": p_rs},
            "chi2_text_vs_sentiment": {"chi2": chi2_ts, "df": df_ts, "p_value": p_ts},
        },
        "test_cases_eda": {
            "count": len(tests),
            "model_target": dict(collections.Counter(t["model_target"] for t in tests)),
            "expected_label_counts": {str(k): v for k, v in sorted(collections.Counter(t["expected_label"] for t in tests).items())},
            "user_device_counts": dict(collections.Counter(t["input"]["user_device"] for t in tests)),
            "prior_purchases_range": [min(t["input"]["prior_purchases"] for t in tests), max(t["input"]["prior_purchases"] for t in tests)],
            "session_mins_range": [min(t["input"]["session_mins"] for t in tests), max(t["input"]["session_mins"] for t in tests)],
        },
        "week1_baselines_clickstream_80_20": {
            "train_size": len(train_rows),
            "test_size": len(test_rows),
            "num_features_encoded": len(feat_names),
            "majority_class_dummy": res_majority,
            "logistic_regression": res_lr,
            "decision_tree_depth5": res_dt,
            "logistic_regression_with_pm_ov_check": res_lr_leaky,
            "top_lr_features": [{"feature": k, "weight": round(v, 4)} for k, v in top_feats],
        },
        "week1_json_test_suite_check": {
            "note": "Trained on overlapping features only (category, device, session_duration_mins); prior_purchases unavailable in clickstream schema.",
            "logistic_regression_on_50_ec_tc": res_tc,
        },
    }

    out_path = BASE_DIR / "week1_metrics.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
