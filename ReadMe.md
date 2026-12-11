# Buyer-Side Contract Risk Classifier

Classifies each sentence in a commercial contract as **favorable**, **neutral**, or **unfavorable** to the buyer.

**Pipeline:** 10 supply and transportation contracts from CUAD → sentence splitting and cleaning → labeling with Claude using a written guide → TF-IDF and DistilBERT models trained on the LLM labels → evaluation against 270 sentences I hand-labeled blind.

## Results (against human labels, 95% bootstrap intervals)

| System | Macro-F1 | Cohen's kappa |
|---|---|---|
| LLM labeler (Claude) | 0.720 (0.66–0.78) | 0.575 (0.49–0.66) |
| TF-IDF + logistic regression | 0.558 (0.49–0.62) | 0.377 (0.29–0.46) |
| DistilBERT | 0.550 (0.48–0.61) | 0.384 (0.29–0.47) |

## Key findings
- **Leakage shortcut caught:** the first model's top features were company names. Masking them as BUYER/SELLER raised macro-F1 from 0.56 to 0.66.
- **DistilBERT tied the bag-of-words baseline** (paired difference −0.009, 95% CI −0.07 to +0.05).
- **The labeling guide contradicted itself** on payment obligations, which explains the largest block of human–LLM disagreement.

## Files
- `contract_classifier_notebook.ipynb`: the full walkthrough with results (start here)
- `contract_classifier.py`: all code, organized by stage
- `labels.csv`: 2,403 LLM-labeled sentences
- `to_label_done.csv`: my 270 blind hand labels
- `tfidf_test_preds.csv`, `bert_test_preds.csv`: saved test-set predictions

## Running it
Download [CUAD v1](https://www.atticusprojectai.org/cuad) and extract it into this folder, then run the notebook. LLM labeling and DistilBERT training load saved results by default; set the switches in Cell 1 to `True` to recompute. Requires pandas, numpy, scikit-learn, requests, torch, and transformers.

*Data: Contract Understanding Atticus Dataset (CUAD v1), The Atticus Project.*
