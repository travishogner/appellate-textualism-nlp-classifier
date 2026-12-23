"""
Measuring Textualism: Computational Statutory Interpretation & Canon Classifier
Author: Travis Hogner, J.D., Ph.D.

Extracts lexical & doctrinal indicators of textualist vs. purposivist statutory interpretation
from appellate opinion excerpts, fits an L2-regularized TF-IDF n-gram classifier, and evaluates
human-vs-model annotation concordance via Cohen's Kappa (inter-coder reliability).
"""

from dataclasses import dataclass, asdict
import json
from pathlib import Path
import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score

TEXTUALIST_PATTERNS = {
    "dictionary_authority": re.compile(
        r"\b(Webster's|Oxford English Dictionary|Black's Law Dictionary|American Heritage Dictionary|ordinary public meaning)\b",
        re.I,
    ),
    "semantic_latin_canons": re.compile(
        r"\b(expressio unius|ejusdem generis|noscitur a sociis|surplusage|superfluous|whole-text canon|in pari materia)\b",
        re.I,
    ),
    "plain_text_primacy": re.compile(
        r"\b(plain meaning|statutory text begins and ends|unambiguous text|text of the statute controls)\b",
        re.I,
    ),
}

PURPOSIVIST_PATTERNS = {
    "legislative_history": re.compile(
        r"\b(Senate Report|House Report|Conference Committee|floor debate|sponsor's statement|S\. Rep\.|H\.R\. Rep\.)\b",
        re.I,
    ),
    "remedial_purpose": re.compile(
        r"\b(remedial purpose|broadly construed to effectuate|mischief Congress sought|overarching legislative intent|spirit of the Act)\b",
        re.I,
    ),
}


@dataclass
class OpinionCanonScore:
    opinion_id: str
    textualist_hits: int
    purposivist_hits: int
    net_textualism_index: float
    tfidf_textualist_prob: float
    predicted_methodology: str


def build_reference_opinion_corpus() -> list[dict]:
    """Curated training/audit excerpts spanning textualist and purposivist statutory construction."""
    return [
        {
            "id": "CA7-STAT-01",
            "label": 1,
            "text": "Our inquiry statutory text begins and ends with the ordinary public meaning at enactment. Consulting Webster's Third and Black's Law Dictionary, and applying noscitur a sociis alongside the rule against surplusage, the unambiguous text of the statute controls without resort to committee reports.",
        },
        {
            "id": "CA5-STAT-02",
            "label": 1,
            "text": "Under expressio unius and ejusdem generis, Congress's enumeration of specific financial instruments excludes catch-all equitable extensions. The Oxford English Dictionary confirms the plain meaning, rendering floor statements irrelevant.",
        },
        {
            "id": "CADC-STAT-03",
            "label": 1,
            "text": "Reading the provision in pari materia with neighboring subsections under the whole-text canon avoids rendering Clause (b) superfluous. Where plain meaning is clear, legislative expectations never enacted into law cannot alter the statutory command.",
        },
        {
            "id": "CA9-STAT-04",
            "label": 1,
            "text": "The American Heritage Dictionary contemporaneous with the 1996 amendments defines the operative verb narrowly, and the plain meaning forecloses agency expansion beyond the unambiguous text.",
        },
        {
            "id": "CA2-STAT-05",
            "label": 0,
            "text": "As detailed in Senate Report No. 98-225 and the Conference Committee narrative, the statute must be broadly construed to effectuate its remedial purpose and address the mischief Congress sought to cure.",
        },
        {
            "id": "CA9-STAT-06",
            "label": 0,
            "text": "House Report H.R. Rep. 101-485 and the sponsor's statement during floor debate demonstrate overarching legislative intent to protect vulnerable consumers within the spirit of the Act rather than rigid literalism.",
        },
        {
            "id": "CA4-STAT-07",
            "label": 0,
            "text": "Examining S. Rep. language and the floor debate surrounding the compromise amendment clarifies the remedial purpose and overarching legislative intent behind the statutory exemption.",
        },
        {
            "id": "CA1-STAT-08",
            "label": 0,
            "text": "Consistent with the Conference Committee report and the mischief Congress sought to eliminate, courts interpret this remedial statute generously to fulfill the spirit of the Act.",
        },
    ]


def count_pattern_hits(text: str, pattern_map: dict[str, re.Pattern]) -> int:
    return sum(len(rx.findall(text)) for rx in pattern_map.values())


def evaluate_corpus(corpus: list[dict]) -> tuple[list[OpinionCanonScore], dict]:
    texts = [row["text"] for row in corpus]
    gold_labels = np.array([row["label"] for row in corpus])

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
    X = vectorizer.fit_transform(texts)
    clf = LogisticRegression(C=2.0, random_state=42)
    clf.fit(X, gold_labels)
    probs = clf.predict_proba(X)[:, 1]
    preds = (probs >= 0.50).astype(int)

    rule_labels = []
    scored_rows: list[OpinionCanonScore] = []
    for idx, row in enumerate(corpus):
        t_hits = count_pattern_hits(row["text"], TEXTUALIST_PATTERNS)
        p_hits = count_pattern_hits(row["text"], PURPOSIVIST_PATTERNS)
        denom = max(t_hits + p_hits, 1)
        net_idx = (t_hits - p_hits) / denom
        rule_labels.append(1 if net_idx >= 0 else 0)

        scored_rows.append(
            OpinionCanonScore(
                opinion_id=row["id"],
                textualist_hits=t_hits,
                purposivist_hits=p_hits,
                net_textualism_index=round(float(net_idx), 4),
                tfidf_textualist_prob=round(float(probs[idx]), 4),
                predicted_methodology="TEXTUALIST" if preds[idx] == 1 else "PURPOSIVIST",
            )
        )

    kappa_gold_vs_rule = float(cohen_kappa_score(gold_labels, rule_labels))
    kappa_gold_vs_tfidf = float(cohen_kappa_score(gold_labels, preds))

    diagnostics = {
        "N_Opinions": len(corpus),
        "Cohens_Kappa_Human_vs_CanonLexicon": round(kappa_gold_vs_rule, 4),
        "Cohens_Kappa_Human_vs_TFIDF_Logit": round(kappa_gold_vs_tfidf, 4),
        "Vocabulary_Features": int(X.shape[1]),
    }
    return scored_rows, diagnostics


def main() -> None:
    out_dir = Path("output")
    out_dir.mkdir(exist_ok=True)

    corpus = build_reference_opinion_corpus()
    scores, diag = evaluate_corpus(corpus)

    pd.DataFrame([asdict(s) for s in scores]).to_csv(out_dir / "opinion_textualism_scores.csv", index=False)
    with open(out_dir / "intercoder_reliability_metrics.json", "w", encoding="utf-8") as f:
        json.dump(diag, f, indent=2)

    print("=== Statutory Interpretation Canon & TF-IDF Classification ===")
    print(pd.DataFrame([asdict(s) for s in scores]).to_string(index=False))
    print("\nInter-Coder Reliability Diagnostics:", diag)


if __name__ == "__main__":
    main()
