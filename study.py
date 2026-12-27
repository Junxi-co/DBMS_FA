"""Detect disguised SQL injection. Query strings are classified, never executed.
Usage: python study.py Modified_SQL_Dataset.csv [--mongo]
"""
import argparse, hashlib, os, random, re
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from urllib.parse import quote, unquote
from uuid import uuid4

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

def _rng(q):  # same query always gets the same disguise
    return random.Random(hashlib.sha256(q.encode("utf-8", "replace")).digest())

def url_encode(q): return quote(q, safe="", errors="replace")
def comments(q):   return q.replace(" ", "/**/")
def mixed_case(q):
    r = _rng(q); return "".join(c.upper() if r.random() < .5 else c.lower() for c in q)
def whitespace(q):
    r = _rng(q); return re.sub(" ", lambda m: r.choice(["  ", "\t", "\n", "   "]), q)

# Disguises the normaliser was NOT designed to reverse
KEYWORDS = r"\b(union|select|where|sleep|and|or)\b"
def split_keyword(q):  # UNION -> UN/**/ION
    return re.sub(KEYWORDS, lambda m: m[0][:len(m[0]) // 2] + "/**/" + m[0][len(m[0]) // 2:], q, flags=re.I)
def exec_comment(q):   # UNION -> /*!UNION*/
    return re.sub(KEYWORDS, r"/*!\1*/", q, flags=re.I)

DISGUISES = {
    "plain": lambda q: q, "url": url_encode, "comments": comments,
    "case": mixed_case, "whitespace": whitespace,
    "combined": lambda q: url_encode(comments(mixed_case(q))),
    "double_url": lambda q: url_encode(url_encode(q)),  # baseline normaliser decodes only once
    "split_keyword": split_keyword, "exec_comment": exec_comment,
}

def _clean(q):
    q = re.sub(r"/\*.*?\*/", " ", q, flags=re.S)
    return " ".join(q.lower().split())

def normalise(q):  # baseline: one URL decode
    return _clean(unquote(q))

def url_decode_all(q, limit=5):
    for _ in range(limit):
        decoded = unquote(q)
        if decoded == q:
            break
        q = decoded
    return q

def normalise_recursive(q):  # proposed improvement
    return _clean(url_decode_all(q))

PIPELINES = [("raw", None), ("normalised", normalise), ("improved", normalise_recursive)]

# Hand-written harmless inputs that look a little like SQL (all label 0)
HARD_BENIGN = [
    "O'Brien", "D'Angelo's Pizza", "rock 'n' roll", "it's 5 o'clock", "Mary-Jane O'Neil",
    "please select a delivery date", "select your size or colour", "tea or coffee",
    "union station, platform 4", "the Credit Union of Johor", "where is my order?",
    "drop me a message", "update my address", "delete my account please", "insert coin to play",
    "50% off all items", "100% cotton", "save 20% or more", "C# and .NET", "2 + 2 = 4",
    "x >= 10 and y <= 20", "if (a == b) { return; }", "/* TODO: tidy this */", "// see notes",
    "-- end of message --", "#1 bestseller", "user@example.com",
    "https://example.com/search?q=shoes&sort=price", "https://example.com/a%20b?x=1%262",
    "C:\\Users\\kavi\\Documents", "price between 10 and 20", "group by age for the trip",
    "order by Friday", "from London to Paris", "Terms & Conditions (2026)", "N/A",
    "SELECT COMMITTEE REPORT", "and/or", "version 1.0 (beta)", "Room 3; Floor 2",
]

def load(path):
    try:
        d = pd.read_csv(path, encoding="utf-8-sig", usecols=["Query", "Label"])
    except UnicodeDecodeError:
        d = pd.read_csv(path, encoding="utf-16", usecols=["Query", "Label"])
    d["Label"] = pd.to_numeric(d.Label, errors="coerce")
    d = d[d.Query.notna() & d.Label.isin([0, 1])].copy()
    d["Query"], d["Label"] = d.Query.astype(str), d.Label.astype(int)
    d = d.drop_duplicates(["Query", "Label"])
    d["key"] = d.Query.map(normalise_recursive)
    d = d[d.key != ""]
    conflict = d.groupby("key").Label.transform("nunique") > 1
    print(f"Rows kept: {(~conflict).sum()}, conflicting labels removed: {conflict.sum()}")
    return d[~conflict].reset_index(drop=True)

def evaluate_fold(d, fold, train, test):
    y_train, y_test = d.Label.iloc[train], d.Label.iloc[test].to_numpy()
    tests = {n: [f(q) for q in d.Query.iloc[test]] for n, f in DISGUISES.items()}
    sample = np.random.default_rng(42).permutation(len(test))[:200]
    models = {
        "logistic": lambda: LogisticRegression(max_iter=2000),
        "forest": lambda: RandomForestClassifier(n_estimators=100, random_state=42),
    }
    rows, hard, alerts = [], [], []
    for model_name, make in models.items():
        for pipeline, prep in PIPELINES:
            print("Fold", fold + 1, "of 5: training", model_name, pipeline, flush=True)
            model = make_pipeline(TfidfVectorizer(
                analyzer="char", ngram_range=(2, 4), lowercase=False, preprocessor=prep,
                max_features=30000), make())
            model.fit(d.Query.iloc[train], y_train)
            flagged = model.predict_proba(HARD_BENIGN)[:, 1] >= .5
            hard.append(dict(fold=fold, model=model_name, pipeline=pipeline,
                             false_positives=int(flagged.sum()), total=len(HARD_BENIGN),
                             fpr=flagged.mean()))
            for variant, queries in tests.items():
                scores = model.predict_proba(queries)[:, 1]
                times = []
                if fold == 0:  # time one query at a time, preprocessing included
                    for i in sample:
                        start = perf_counter()
                        model.predict_proba([queries[i]])
                        times.append(1000 * (perf_counter() - start))
                tn, fp, fn, tp = map(int, confusion_matrix(
                    y_test, scores >= .5, labels=[0, 1]).ravel())
                rows.append(dict(
                    fold=fold, model=model_name, pipeline=pipeline, variant=variant,
                    tn=tn, fp=fp, fn=fn, tp=tp, recall=tp / (tp + fn), fpr=fp / (fp + tn),
                    precision=tp / max(tp + fp, 1), f1=2 * tp / (2 * tp + fp + fn),
                    median_ms=np.median(times) if times else np.nan,
                    p95_ms=np.percentile(times, 95) if times else np.nan))
                if fold == 0:  # only the first fold is logged to MongoDB
                    alerts += [dict(
                        model=model_name, pipeline=pipeline, variant=variant,
                        row=int(test[i]), label=int(y_test[i]), score=float(scores[i]),
                        query_sha256=hashlib.sha256(queries[i].encode("utf-8", "replace")).hexdigest(),
                        created=datetime.now(timezone.utc))
                        for i in np.flatnonzero(scores >= .5)]
    return rows, hard, alerts

def evaluate(d):
    split = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    rows, hard, alerts = [], [], []
    for fold, (train, test) in enumerate(split.split(d, d.Label, d.key)):
        r, h, a = evaluate_fold(d, fold, train, test)
        rows += r; hard += h; alerts += a
    return pd.DataFrame(rows), pd.DataFrame(hard), alerts

def save(folds, hard, folder):
    keys = ["model", "pipeline", "variant"]
    values = ["recall", "fpr", "precision", "f1", "median_ms", "p95_ms"]
    folder.mkdir(exist_ok=True)
    folds.to_csv(folder / "metrics_folds.csv", index=False)
    table = folds.groupby(keys, sort=False)[values].mean().reset_index()
    table.to_csv(folder / "metrics.csv", index=False)  # mean of folds (used by plot.py)
    folds.groupby(keys, sort=False)[values[:4]].agg(["mean", "std"]).to_csv(folder / "metrics_summary.csv")
    hard.groupby(["model", "pipeline"], sort=False)[["false_positives", "fpr"]].agg(
        ["mean", "std"]).to_csv(folder / "hard_benign.csv")
    r = table.pivot(index=["model", "pipeline"], columns="variant", values="recall") * 100
    summary = []
    for m in ["logistic", "forest"]:
        for v in list(DISGUISES)[1:]:
            plain, raw = r.loc[(m, "raw"), "plain"], r.loc[(m, "raw"), v]
            base, new = r.loc[(m, "normalised"), v], r.loc[(m, "improved"), v]
            summary.append(dict(model=m, variant=v, recall_loss_points=plain - raw,
                                baseline_recall=base, improved_recall=new,
                                improvement_points=new - base))
    pd.DataFrame(summary).to_csv(folder / "recall_change.csv", index=False)
    print(table[keys + ["recall", "fpr"]].round(4).to_string(index=False))
    print(hard.groupby(["model", "pipeline"], sort=False).fpr.mean().round(4).to_string())

def logging_tests(db, alerts, run, folder):
    """Cost of logging one alert at a time, and what the index does for reads."""
    from pymongo import WriteConcern
    rows = []
    for indexed in [False, True]:
        for concern, options in [("w=0", {"w": 0}), ("w=1", {"w": 1}), ("w=1,j=true", {"w": 1, "j": True})]:
            for repeat in range(3):
                db.overhead_test.drop()
                if indexed:
                    prepare(db, "overhead_test")
                else:
                    db.create_collection("overhead_test", validator=SCHEMA)
                coll = db.overhead_test.with_options(write_concern=WriteConcern(**options))
                docs = [dict(alerts[i % len(alerts)], run=run, row=i) for i in range(1000)]
                times = []
                begin = perf_counter()
                for doc in docs:
                    start = perf_counter()
                    coll.insert_one(doc)
                    times.append(1000 * (perf_counter() - start))
                total = perf_counter() - begin
                rows.append(dict(indexed=indexed, write_concern=concern, repeat=repeat,
                                 writes_per_s=1000 / total, median_ms=np.median(times),
                                 p95_ms=np.percentile(times, 95)))
    pd.DataFrame(rows).to_csv(folder / "logging_overhead.csv", index=False)
    print(pd.DataFrame(rows).groupby(["indexed", "write_concern"])[
        ["writes_per_s", "median_ms", "p95_ms"]].median().round(3).to_string())

    plans = []
    for indexed in [False, True]:
        db.index_test.drop()
        coll = prepare(db, "index_test") if indexed else db.create_collection("index_test")
        coll.insert_many([dict(alerts[i % len(alerts)], run=run, row=i) for i in range(100000)])
        query = {"run": run, "model": "logistic", "pipeline": "improved", "variant": "url"}
        stats = coll.find(query).explain()["executionStats"]
        plans.append(dict(indexed=indexed, returned=stats["nReturned"],
                          docs_examined=stats["totalDocsExamined"],
                          keys_examined=stats["totalKeysExamined"],
                          time_ms=stats["executionTimeMillis"]))
    db.overhead_test.drop(); db.index_test.drop()
    pd.DataFrame(plans).to_csv(folder / "index_explain.csv", index=False)
    print(pd.DataFrame(plans).to_string(index=False))

SCHEMA = {"$jsonSchema": {
    "bsonType": "object",
    "required": ["run", "model", "pipeline", "variant", "row", "label", "score",
                 "query_sha256", "created"],
    "properties": {
        "run": {"bsonType": "string"},
        "model": {"enum": ["logistic", "forest"]},
        "pipeline": {"enum": [name for name, _ in PIPELINES]},
        "variant": {"enum": list(DISGUISES)},
        "row": {"bsonType": ["int", "long"], "minimum": 0},
        "label": {"enum": [0, 1]},
        "score": {"bsonType": "double", "minimum": 0, "maximum": 1},
        "query_sha256": {"bsonType": "string", "minLength": 64, "maxLength": 64},
        "created": {"bsonType": "date"}}}}

def prepare(db, name):
    if name not in db.list_collection_names():
        db.create_collection(name, validator=SCHEMA)
    else:
        db.command("collMod", name, validator=SCHEMA)
    db[name].create_index([("run", 1), ("model", 1), ("pipeline", 1),
                           ("variant", 1), ("row", 1)], unique=True)
    return db[name]

def mongo_tests(uri, alerts, folder):
    from pymongo import MongoClient
    from pymongo.errors import DuplicateKeyError, WriteError
    run = uuid4().hex
    with MongoClient(uri, serverSelectionTimeoutMS=5000) as client:
        db = client.seg2102
        log = prepare(db, "detections")
        log.insert_many([dict(a, run=run) for a in alerts])
        print("Run", run, "logged", log.count_documents({"run": run}), "of", len(alerts))

        # Data integrity
        good = dict(alerts[0], run=run + "-check")
        checks = []  # each test gets its own run, so one failure cannot hide another
        for test, bad in [("score above 1", {"score": 2.0}), ("unknown label", {"label": 5}),
                          ("unknown model", {"model": "x"}), ("wrong type", {"row": "one"})]:
            try:
                log.insert_one(dict(good, run=f"{run}-check-{test}", **bad)); rejected = False
            except WriteError:
                rejected = True
            checks.append(dict(test=test, rejected=rejected))
        log.insert_one(dict(good))
        try:
            log.insert_one(dict(good)); rejected = False
        except DuplicateKeyError:
            rejected = True
        checks.append(dict(test="duplicate alert", rejected=rejected))
        log.delete_many({"run": {"$regex": f"^{run}-check"}})
        pd.DataFrame(checks).to_csv(folder / "integrity.csv", index=False)

        # Scalability: synthetic copies of real alerts in a scratch collection
        scale = []
        for size in [1000, 10000, 100000]:
            for repeat in range(3):
                db.scale_test.drop()
                coll = prepare(db, "scale_test")
                docs = [dict(alerts[i % len(alerts)], run=run, row=i) for i in range(size)]
                start = perf_counter()
                coll.insert_many(docs)
                insert_ms = 1000 * (perf_counter() - start)
                start = perf_counter()
                list(coll.find({"run": run, "model": "logistic"}).limit(100))
                find_ms = 1000 * (perf_counter() - start)
                start = perf_counter()
                list(coll.aggregate([{"$match": {"run": run}},
                                     {"$group": {"_id": "$variant", "n": {"$sum": 1}}}]))
                agg_ms = 1000 * (perf_counter() - start)
                stats = db.command("collStats", "scale_test")
                scale.append(dict(records=size, repeat=repeat, insert_ms=insert_ms,
                                  find_ms=find_ms, aggregate_ms=agg_ms,
                                  data_mb=stats["size"] / 1e6,
                                  index_mb=stats["totalIndexSize"] / 1e6))
        db.scale_test.drop()
        logging_tests(db, alerts, run, folder)
        pd.DataFrame(scale).to_csv(folder / "scalability.csv", index=False)
        print("MongoDB version", client.server_info()["version"])
        print(pd.DataFrame(checks).to_string(index=False))
        print(pd.DataFrame(scale).groupby("records").median().round(2).to_string())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", type=Path)
    ap.add_argument("--mongo", action="store_true")
    a = ap.parse_args()
    folds, hard, alerts = evaluate(load(a.csv))
    folder = Path("results")
    save(folds, hard, folder)
    if a.mongo:
        mongo_tests(os.getenv("MONGODB_URI", "mongodb://127.0.0.1:27017"), alerts, folder)

if __name__ == "__main__":
    main()
