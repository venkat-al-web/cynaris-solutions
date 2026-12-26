"""
RetailSense Pvt Ltd — Week 1 (Improved): Dataset Prep, EDA, Leakage Audit & Baseline Models
Includes p102_product_reviews.csv (1,000 rows; official 800 train / 200 holdout) PLUS original
clickstream (1,000 rows), legacy reviews (800 rows), and EC-TC test cases (50 cases).
Zero external dependencies (pure Python stdlib).
"""
import csv
import json
import math
import random
import re
import statistics
import collections
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"


# ---------- Minimal Statistical & ML Utilities ----------

def tokenize(text):
    return re.findall(r"[a-z]+", text.lower())


def gamma_q(a, x):
    if x < 0 or a <= 0:
        return 1.0
    if x == 0:
        return 1.0
    gln = math.lgamma(a)
    if x < a + 1.0:
        ap, s, delta = a, 1.0 / a, 1.0 / a
        for _ in range(200):
            ap += 1.0
            delta *= x / ap
            s += delta
            if abs(delta) < abs(s) * 1e-12:
                break
        return max(0.0, min(1.0, 1.0 - s * math.exp(-x + a * math.log(x) - gln)))
    b, c = x + 1.0 - a, 1e30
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
    counts = collections.Counter(pairs)
    xs = sorted(set(x for x, _ in pairs))
    ys = sorted(set(y for _, y in pairs))
    n = len(pairs)
    rx = {x: sum(counts[(x, y)] for y in ys) for x in xs}
    cy = {y: sum(counts[(x, y)] for x in xs) for y in ys}
    chi2 = sum(
        (counts[(x, y)] - (rx[x] * cy[y] / n)) ** 2 / (rx[x] * cy[y] / n)
        for x in xs for y in ys if rx[x] * cy[y] > 0
    )
    df = max(1, (len(xs) - 1) * (len(ys) - 1))
    return round(chi2, 4), df, round(gamma_q(df / 2.0, chi2 / 2.0), 4)


def stratified_split(labels, test_frac=0.2, seed=42):
    rng = random.Random(seed)
    by_cls = collections.defaultdict(list)
    for i, lbl in enumerate(labels):
        by_cls[lbl].append(i)
    tr, te = [], []
    for lbl in sorted(by_cls):
        idxs = list(by_cls[lbl])
        rng.shuffle(idxs)
        k = max(1, int(round(len(idxs) * test_frac)))
        te.extend(idxs[:k]); tr.extend(idxs[k:])
    rng.shuffle(tr); rng.shuffle(te)
    return tr, te


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-min(z, 60.0)))
    ez = math.exp(max(z, -60.0))
    return ez / (1.0 + ez)


def softmax(logits):
    m = max(logits)
    exps = [math.exp(max(v - m, -60.0)) for v in logits]
    s = sum(exps)
    return [e / s for e in exps]


def fit_logistic_binary(X, y, lr=0.1, l2=1.0, epochs=400):
    n, d = len(X), len(X[0])
    w, b = [0.0] * d, 0.0
    for _ in range(epochs):
        gw, gb = [0.0] * d, 0.0
        for xi, yi in zip(X, y):
            err = sigmoid(sum(wj * xj for wj, xj in zip(w, xi)) + b) - yi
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


def fit_softmax_logreg(X, y, classes, lr=0.8, l2=0.5, epochs=350):
    n, d, k = len(X), len(X[0]), len(classes)
    c2i = {c: i for i, c in enumerate(classes)}
    W = [[0.0] * d for _ in range(k)]
    b = [0.0] * k
    for _ in range(epochs):
        gW = [[0.0] * d for _ in range(k)]
        gb = [0.0] * k
        for xi, yi in zip(X, y):
            logits = [sum(W[c][j] * xi[j] for j in range(d)) + b[c] for c in range(k)]
            probs = softmax(logits)
            ti = c2i[yi]
            for c in range(k):
                err = probs[c] - (1.0 if c == ti else 0.0)
                gb[c] += err
                for j in range(d):
                    if xi[j] != 0.0:
                        gW[c][j] += err * xi[j]
        inv_n = 1.0 / n
        for c in range(k):
            for j in range(d):
                W[c][j] -= lr * (gW[c][j] * inv_n + l2 * W[c][j] * inv_n)
            b[c] -= lr * gb[c] * inv_n
    return W, b


def predict_softmax_logreg(X, W, b, classes):
    preds = []
    d, k = len(X[0]), len(classes)
    for xi in X:
        logits = [sum(W[c][j] * xi[j] for j in range(d)) + b[c] for c in range(k)]
        probs = softmax(logits)
        preds.append(classes[max(range(k), key=lambda i: probs[i])])
    return preds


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
        cnt = collections.Counter(y)
        n = len(y)
        probs = {c: cnt.get(c, 0) / n for c in self.classes}
        pred = max(self.classes, key=lambda c: (cnt.get(c, 0), c))
        if depth >= self.max_depth or n < self.min_samples_split or len(cnt) <= 1:
            return {"leaf": True, "pred": pred, "probs": probs}
        d, base_g = len(X[0]), gini(y)
        best_gain, best_f, best_t = 1e-9, None, None
        for j in range(d):
            vals = sorted(set(row[j] for row in X))
            if len(vals) <= 1:
                continue
            cands = (
                [vals[int(k * len(vals) / 10.0)] for k in range(1, 10)]
                if len(vals) > 12
                else [(vals[k] + vals[k + 1]) / 2.0 for k in range(len(vals) - 1)]
            )
            for thr in cands:
                ly, ry = [], []
                for row, yi in zip(X, y):
                    (ly if row[j] <= thr else ry).append(yi)
                if len(ly) < self.min_samples_leaf or len(ry) < self.min_samples_leaf:
                    continue
                gain = base_g - ((len(ly) / n) * gini(ly) + (len(ry) / n) * gini(ry))
                if gain > best_gain:
                    best_gain, best_f, best_t = gain, j, thr
        if best_f is None:
            return {"leaf": True, "pred": pred, "probs": probs}
        lX, ly, rX, ry = [], [], [], []
        for row, yi in zip(X, y):
            if row[best_feat_val := best_f] <= best_t:
                lX.append(row); ly.append(yi)
            else:
                rX.append(row); ry.append(yi)
        return {"leaf": False, "feat": best_f, "thr": best_t,
                "left": self._build(lX, ly, depth + 1), "right": self._build(rX, ry, depth + 1)}

    def fit(self, X, y):
        self.classes = sorted(set(y))
        self.tree = self._build(X, y, 0)
        return self

    def _one(self, x):
        node = self.tree
        while not node["leaf"]:
            node = node["left"] if x[node["feat"]] <= node["thr"] else node["right"]
        return node["pred"], node["probs"]

    def predict(self, X):
        return [self._one(x)[0] for x in X]

    def predict_proba(self, X):
        return [self._one(x)[1] for x in X]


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
    pos = [p for p, yt in zip(y_prob, y_true) if yt == 1]
    neg = [p for p, yt in zip(y_prob, y_true) if yt == 0]
    auc = sum(1.0 if a > b else (0.5 if a == b else 0.0) for a in pos for b in neg) / (len(pos) * len(neg)) if (pos and neg) else 0.5
    return {
        "accuracy": round(acc, 4), "precision": round(prec, 4),
        "recall": round(rec, 4), "f1": round(f1, 4), "roc_auc": round(auc, 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def multiclass_metrics(y_true, y_pred, classes):
    n = len(y_true)
    acc = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp) / n
    cm = {c: {c2: 0 for c2 in classes} for c in classes}
    for yt, yp in zip(y_true, y_pred):
        cm[yt][yp] += 1
    precs, recs, f1s, ws = [], [], [], []
    for c in classes:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp == c)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != c and yp == c)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp != c)
        supp = sum(1 for yt in y_true if yt == c)
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) else 0.0
        precs.append(p); recs.append(r); f1s.append(f1); ws.append(supp)
    k = len(classes)
    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(sum(precs) / k, 4),
        "macro_recall": round(sum(recs) / k, 4),
        "macro_f1": round(sum(f1s) / k, 4),
        "weighted_f1": round(sum(f * w for f, w in zip(f1s, ws)) / n, 4),
        "correct": sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp),
        "total": n,
        "confusion_matrix": cm,
    }


def build_tfidf_unigram(train_rows, test_rows):
    tr_toks = [tokenize(r["review_text"]) for r in train_rows]
    vocab = sorted(set(t for ts in tr_toks for t in ts))
    df = collections.Counter(t for ts in tr_toks for t in set(ts))
    n = len(train_rows)
    idf = {t: math.log((1.0 + n) / (1.0 + df[t])) + 1.0 for t in vocab}

    def transform(rows):
        out = []
        for r in rows:
            ts = tokenize(r["review_text"])
            tc = collections.Counter(ts)
            denom = max(1, len(ts))
            vec = [(tc[t] / denom) * idf[t] for t in vocab]
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out

    return transform(train_rows), transform(test_rows), vocab


def preprocess_clickstream(train_rows, test_rows):
    num_cols = ["product_views", "add_to_cart", "session_duration_mins",
                "return_visitor", "discount_applied", "recommendation_clicked",
                "has_search", "month", "is_weekend", "cart_per_view"]
    cat_cols = ["city", "device", "category", "search_query_clean"]
    means = {c: statistics.mean(float(r[c]) for r in train_rows) for c in num_cols}
    stds = {c: (statistics.stdev(float(r[c]) for r in train_rows) or 1.0) for c in num_cols}
    cats = {c: sorted(set(r[c] for r in train_rows)) for c in cat_cols}

    def transform(rows):
        out = []
        for r in rows:
            v = [(float(r[c]) - means[c]) / stds[c] for c in num_cols]
            for c in cat_cols:
                v += [1.0 if r[c] == val else 0.0 for val in cats[c]]
            out.append(v)
        return out

    return transform(train_rows), transform(test_rows), len(num_cols) + sum(len(v) for v in cats.values())


def main():
    p102 = list(csv.DictReader(open(DATA_DIR / "p102_product_reviews.csv", encoding="utf-8")))
    clicks = list(csv.DictReader(open(DATA_DIR / "aiml_ecommerce_clickstream.csv", encoding="utf-8")))
    old_rev = list(csv.DictReader(open(DATA_DIR / "aiml_product_reviews.csv", encoding="utf-8")))
    tests = json.load(open(DATA_DIR / "aiml_test_cases.json", encoding="utf-8"))

    # --- 1. Clean & Save p102_product_reviews_cleaned.csv ---
    cleaned_p102 = []
    for r in p102:
        row = dict(r)
        row["review_text_clean"] = " ".join(tokenize(row["review_text"]))
        row["word_count"] = str(len(tokenize(row["review_text"])))
        row["char_count"] = str(len(row["review_text"]))
        cleaned_p102.append(row)
    with open(DATA_DIR / "p102_product_reviews_cleaned.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cleaned_p102[0].keys()))
        w.writeheader(); w.writerows(cleaned_p102)

    # --- 2. Week 1 Baseline on p102_product_reviews.csv (PRIMARY: Official 800 train / 200 holdout, NO rating!) ---
    tr_p102 = [r for r in cleaned_p102 if r["split"] == "train"]
    ho_p102 = [r for r in cleaned_p102 if r["split"] == "holdout"]
    y_tr_p = [r["sentiment"] for r in tr_p102]
    y_ho_p = [r["sentiment"] for r in ho_p102]
    classes = sorted(set(y_tr_p))

    Xtr_p, Xho_p, vocab_p = build_tfidf_unigram(tr_p102, ho_p102)
    maj_p = collections.Counter(y_tr_p).most_common(1)[0][0]
    res_p_maj = multiclass_metrics(y_ho_p, [maj_p] * len(y_ho_p), classes)

    Wp, bp = fit_softmax_logreg(Xtr_p, y_tr_p, classes, lr=1.2, l2=0.5, epochs=350)
    pred_p_lr = predict_softmax_logreg(Xho_p, Wp, bp, classes)
    res_p_lr = multiclass_metrics(y_ho_p, pred_p_lr, classes)

    dt_p = DecisionTree(max_depth=6, min_samples_leaf=5, min_samples_split=10).fit(Xtr_p, y_tr_p)
    pred_p_dt = dt_p.predict(Xho_p)
    res_p_dt = multiclass_metrics(y_ho_p, pred_p_dt, classes)

    # --- 3. Clean & Baseline on Clickstream (Supplementary dataset) ---
    cleaned_clicks = []
    for r in clicks:
        row = dict(r)
        sq = row["search_query"].strip()
        row["has_search"] = "0" if sq == "" else "1"
        row["search_query_clean"] = "no_search" if sq == "" else sq
        dt = datetime.strptime(row["date"], "%Y-%m-%d")
        row["month"] = str(dt.month)
        row["is_weekend"] = "1" if dt.weekday() >= 5 else "0"
        pv, atc = float(row["product_views"]), float(row["add_to_cart"])
        row["cart_per_view"] = f"{(atc / pv) if pv > 0 else 0.0:.4f}"
        cleaned_clicks.append(row)
    with open(DATA_DIR / "clickstream_cleaned.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cleaned_clicks[0].keys()))
        w.writeheader(); w.writerows(cleaned_clicks)

    y_all_c = [int(r["label_purchased"]) for r in cleaned_clicks]
    tr_i, te_i = stratified_split(y_all_c, 0.2, 42)
    tr_c, te_c = [cleaned_clicks[i] for i in tr_i], [cleaned_clicks[i] for i in te_i]
    yc_tr, yc_te = [y_all_c[i] for i in tr_i], [y_all_c[i] for i in te_i]
    Xc_tr, Xc_te, n_c_feats = preprocess_clickstream(tr_c, te_c)
    wc, bc = fit_logistic_binary(Xc_tr, yc_tr, lr=0.1, l2=1.0, epochs=400)
    pc_lr = predict_proba_logistic(Xc_te, wc, bc)
    res_c_lr = binary_metrics(yc_te, [1 if p >= 0.5 else 0 for p in pc_lr], pc_lr)
    dtc = DecisionTree(max_depth=5, min_samples_leaf=5, min_samples_split=10).fit(Xc_tr, yc_tr)
    pc_dt = [p.get(1, 0.0) for p in dtc.predict_proba(Xc_te)]
    res_c_dt = binary_metrics(yc_te, dtc.predict(Xc_te), pc_dt)

    # Stats
    pm_vs_lp = collections.Counter((r["purchase_made"], r["label_purchased"]) for r in clicks)
    chi2_pm, _, p_pm = chi_square_independence([(r["purchase_made"], r["label_purchased"]) for r in clicks])
    chi2_old_ts, _, p_old_ts = chi_square_independence([(r["review_text"], r["sentiment"]) for r in old_rev])

    summary = {
        "p102_reviews_eda": {
            "rows": len(p102),
            "cols": len(p102[0]),
            "unique_reviews": len(set(r["review_id"] for r in p102)),
            "unique_products": len(set(r["product_id"] for r in p102)),
            "missing_values": sum(1 for r in p102 for v in r.values() if v.strip() == ""),
            "date_range": [min(r["review_date"] for r in p102), max(r["review_date"] for r in p102)],
            "split_counts": dict(collections.Counter(r["split"] for r in p102)),
            "categories": dict(sorted(collections.Counter(r["category"] for r in p102).items())),
            "sentiment_overall": dict(sorted(collections.Counter(r["sentiment"] for r in p102).items())),
            "sentiment_train": dict(sorted(collections.Counter(y_tr_p).items())),
            "sentiment_holdout": dict(sorted(collections.Counter(y_ho_p).items())),
            "rating_counts": dict(sorted(collections.Counter(r["rating"] for r in p102).items())),
            "unique_review_texts": len(set(r["review_text"] for r in p102)),
            "holdout_seen_texts_in_train": sum(1 for r in ho_p102 if r["review_text"] in set(x["review_text"] for x in tr_p102)),
            "rating_leakage_note": "rating deterministically maps to sentiment (1-2=negative, 3=neutral, 4-5=positive); EXCLUDED from all modeling features.",
            "tfidf_vocab_size": len(vocab_p),
        },
        "p102_week1_baselines_holdout_200": {
            "majority_dummy": res_p_maj,
            "logistic_regression_tfidf": res_p_lr,
            "decision_tree_depth6": res_p_dt,
        },
        "legacy_datasets_audit": {
            "clickstream_rows": len(clicks),
            "clickstream_missing_search_query": sum(1 for r in clicks if r["search_query"].strip() == ""),
            "clickstream_pm_vs_lp_agree_pct": round(100.0 * (pm_vs_lp[("1", "1")] + pm_vs_lp[("0", "0")]) / len(clicks), 1),
            "clickstream_pm_vs_lp_p": p_pm,
            "clickstream_encoded_features": n_c_feats,
            "clickstream_logreg_baseline": res_c_lr,
            "clickstream_dt_baseline": res_c_dt,
            "old_reviews_rows": len(old_rev),
            "old_reviews_unique_texts": len(set(r["review_text"] for r in old_rev)),
            "old_reviews_text_vs_sentiment_p": p_old_ts,
            "ec_tc_count": len(tests),
            "ec_tc_label_counts": {str(k): v for k, v in sorted(collections.Counter(t["expected_label"] for t in tests).items())},
        },
    }

    with open(BASE_DIR / "week1_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
