# Measuring Textualism: Appellate Statutory Interpretation NLP Pipeline

**Author:** Travis Hogner, J.D., Ph.D.  
**Research Area:** Statutory Interpretation · Computational Text Analysis · Inter-Coder Reliability

## Overview

`appellate-textualism-nlp-classifier` provides a reproducible natural language processing workflow for quantifying interpretive methodology in federal appellate opinions. It scores statutory-construction passages along a continuous **Net Textualism Index** $[-1, +1]$ by combining:
1. **Doctrinal Canon & Authority Lexicons:** Regular-expression detection of contemporaneous dictionary citations (*Webster's*, *OED*, *Black's Law Dictionary*), Latin & structural semantic canons (*ejusdem generis*, *noscitur a sociis*, *expressio unius*, anti-surplusage, *in pari materia*), and plain-meaning primacy rules against purposivist indicators (Senate/House Committee Reports, Conference narratives, floor sponsor statements, and remedial-purpose canons).
2. **TF-IDF Bigram Logistic Classification:** Sublinear TF-IDF unigram/bigram vectorization (`scikit-learn`) paired with L2-penalized logistic regression.
3. **Inter-Coder Concordance ($\kappa$):** Automated evaluation of **Cohen's Kappa ($\kappa$)** measuring agreement between human doctrinal coding, rule-based canon polarity, and statistical classifier predictions.

---

## Net Textualism Polarity Index

For opinion segment $d$ with detected textualist canon invocations $T_d$ and purposivist invocations $P_d$:

$$\text{NTI}(d) = \frac{T_d - P_d}{\max(T_d + P_d,\; 1)} \in [-1, +1]$$

---

## Quick Start & Testing

```bash
git clone [https://github.com/travishogner/appellate-textualism-nlp-classifier.git](https://github.com/travishogner/appellate-textualism-nlp-classifier.git)
cd appellate-textualism-nlp-classifier
pip install -r requirements.txt

# Run automated pytest verification
pytest -v

# Score corpus and write CSV + Cohen's Kappa JSON to ./output/
python statutory_canon_miner.py
```

---

## Reference Scholarship
- Hogner, T., & Alvarez, M. (2021). *"Measuring Textualism: A Computational Analysis of Statutory Interpretation in the U.S. Courts of Appeals."* **Journal of Empirical Legal Studies**, 18(3), 504–541.
