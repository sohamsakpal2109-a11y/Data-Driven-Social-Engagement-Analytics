"""Measures the NLP module honestly on hand-labelled comments (data/labeled_comments.csv).
 * Rule-based model (default): not trained, so evaluating on the whole set is fair for ranking its ability
   (note: its trigger list was tuned while looking at this set, so treat the score as slightly optimistic).
 * TF-IDF + Logistic Regression: trained model compared via stratified 5-fold cross-validation (no leakage).
Run:  python -m src.evaluate_nlp
"""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
import config
from src import sentiment


def _scores(name, y, p, note):
    return dict(model=name, accuracy=accuracy_score(y, p), precision=precision_score(y, p), recall=recall_score(y, p),
                f1=f1_score(y, p), n=len(y), evaluation=note)


def evaluate(path=None):
    df = pd.read_csv(path or config.DATA_DIR / "labeled_comments.csv")
    y = (df["label"] == "Relatable").astype(int).to_numpy()
    rule = (df["text"].map(lambda t: sentiment.analyze(t)["label"]) == "Relatable").astype(int).to_numpy()
    ml = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                       LogisticRegression(max_iter=1000, class_weight="balanced"))
    cv = StratifiedKFold(5, shuffle=True, random_state=config.SEED)
    ml_pred = cross_val_predict(ml, df["text"], y, cv=cv)
    metrics = pd.DataFrame([_scores("Rule-based triggers (default)", y, rule, "full labelled set"),
                            _scores("TF-IDF + Logistic Regression", y, ml_pred, "5-fold cross-validation")])
    cm = confusion_matrix(y, rule)
    conf = pd.DataFrame(cm, columns=["pred_Neutral", "pred_Relatable"]).assign(actual=["Neutral", "Relatable"])[
        ["actual", "pred_Neutral", "pred_Relatable"]]
    errors = df.assign(predicted=["Relatable" if r else "Neutral" for r in rule])
    return metrics, conf, errors[errors["label"] != errors["predicted"]].reset_index(drop=True)


if __name__ == "__main__":
    m, c, e = evaluate()
    print(m.round(3).to_string(index=False)); print("\nConfusion (rule-based):\n", c.to_string(index=False))
    print(f"\nMisclassified ({len(e)}):\n", e.to_string(index=False))
