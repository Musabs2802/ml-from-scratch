"""Naive Bayes on real data.

1. Gaussian NB:    Wine, 3 cultivars from 13 continuous chemical measurements
2. Multinomial NB: SMS Spam Collection, spam filter from word counts

Run from the repository root:

    python -m mlfromscratch.naive_bayes.demo
"""

import numpy as np

from mlfromscratch import metrics
from mlfromscratch._demo_utils import confusion_table, section, table, title
from mlfromscratch.datasets import load_sms_spam, load_wine
from mlfromscratch.feature_extraction import CountVectorizer
from mlfromscratch.model_selection import cross_val_score, train_test_split
from mlfromscratch.naive_bayes import GaussianNB, MultinomialNB


def gaussian_demo():
    title("Gaussian Naive Bayes from scratch | Wine (3 cultivars)")
    data = load_wine()
    X_train, X_test, y_train, y_test = train_test_split(
        data.X, data.y, test_size=0.3, random_state=42, stratify=data.y
    )
    model = GaussianNB().fit(X_train, y_train)
    y_pred = model.predict(X_test)
    cv = cross_val_score(GaussianNB(), data.X, data.y, cv=5, random_state=0)
    print(f"Priors P(cultivar): {dict(zip(model.classes_.tolist(), model.class_prior_.round(3).tolist()))}")
    print(f"Test accuracy: {metrics.accuracy_score(y_test, y_pred):.4f}   "
          f"5-fold CV accuracy (all data): {cv.mean():.4f} +/- {cv.std():.4f}")
    print(confusion_table(y_test, y_pred, model.classes_.tolist()))

    section("What the model learned: per-class mean (std) of three features")
    rows = []
    for name in ["alcohol", "flavanoids", "proline"]:
        j = data.feature_names.index(name)
        rows.append((name, *[f"{model.theta_[k, j]:.2f} ({np.sqrt(model.var_[k, j]):.2f})"
                             for k in range(3)]))
    print(table(rows, ["feature", "cultivar 1", "cultivar 2", "cultivar 3"]))

    section("Posterior probabilities P(cultivar | x)")
    proba = model.predict_proba(X_test)
    confident = np.mean(proba.max(axis=1) > 0.99)
    print(f"{confident:.0%} of test wines get a top posterior above 0.99 (NB is typically overconfident).")
    wrong = np.flatnonzero(y_pred != y_test)
    least_sure = int(np.argmin(proba.max(axis=1)))
    for label, i in [("misclassified", w) for w in wrong] + [("least certain", least_sure)]:
        print(f"  {label:<13} true {y_test[i]}, predicted {y_pred[i]}: "
              + ", ".join(f"P({c})={p:.4f}" for c, p in zip(model.classes_, proba[i])))

    section("The 'naive' assumption: features are NOT independent")
    corr = np.corrcoef(X_train[y_train == 1].T)
    j1, j2 = data.feature_names.index("flavanoids"), data.feature_names.index("total_phenols")
    print(f"Within cultivar 1, corr(flavanoids, total_phenols) = {corr[j1, j2]:.2f}; "
          "NB ignores this, yet still classifies well.")


def multinomial_demo():
    title("Multinomial Naive Bayes from scratch | SMS spam filter")
    texts, labels = load_sms_spam(return_X_y=True)
    t_train, t_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    vectorizer = CountVectorizer(min_df=2)
    X_train = vectorizer.fit_transform(t_train)      # vocabulary learned on training messages only
    X_test = vectorizer.transform(t_test)
    print(f"Messages: train {len(t_train)}, test {len(t_test)}; vocabulary: {X_train.shape[1]} words")
    print(f"Class balance (train): {dict(zip(*(a.tolist() for a in np.unique(y_train, return_counts=True))))}")

    section("Laplace/Lidstone smoothing strength alpha")
    rows = []
    for alpha in [0.01, 0.1, 0.5, 1.0, 2.0]:
        pred = MultinomialNB(alpha=alpha).fit(X_train, y_train).predict(X_test)
        rows.append((alpha, metrics.accuracy_score(y_test, pred),
                     metrics.precision_score(y_test, pred, pos_label="spam"),
                     metrics.recall_score(y_test, pred, pos_label="spam")))
    print(table(rows, ["alpha", "accuracy", "precision (spam)", "recall (spam)"]))

    model = MultinomialNB(alpha=1.0).fit(X_train, y_train)
    y_pred = model.predict(X_test)
    section("Test-set evaluation (alpha = 1, Laplace smoothing)")
    print(metrics.classification_report(y_test, y_pred))
    print()
    print(confusion_table(y_test, y_pred, ["ham", "spam"]))

    section("Most spam-indicative words: log P(word|spam) - log P(word|ham)")
    words = vectorizer.get_feature_names_out()
    spam, ham = model.classes_.tolist().index("spam"), model.classes_.tolist().index("ham")
    ratio = model.feature_log_prob_[spam] - model.feature_log_prob_[ham]
    top = np.argsort(-ratio)[:12]
    print(", ".join(f"{words[i]} ({ratio[i]:.1f})" for i in top))

    section("Try it on new messages")
    examples = [
        "Congratulations! You have won a FREE prize. Call now to claim your cash reward",
        "Hey, are we still meeting for lunch tomorrow?",
        "URGENT: your mobile number has been selected for a 2000 bonus. Text WIN to 80086",
        "Can you pick up some milk on the way home",
    ]
    proba = model.predict_proba(vectorizer.transform(examples))
    for text, p in zip(examples, proba[:, spam]):
        print(f"  P(spam) = {p:.4f}  {'SPAM' if p >= 0.5 else 'ham '}  | {text}")


def main():
    gaussian_demo()
    multinomial_demo()


if __name__ == "__main__":
    main()
