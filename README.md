<div align="center">

# Sentiment Analysis on IMDb Movie Reviews

**Classical Machine Learning vs. Fine-Tuned BERT**

An experimental NLP benchmark exploring accuracy, linguistic robustness and computational efficiency in binary sentiment classification.

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![Colab](https://img.shields.io/badge/Google_Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)

[Notebook](sentiment_analysis.ipynb) · [Methodology](#methodology) · [Results](#experimental-results) · [Getting started](#getting-started)

| Test reviews | Best accuracy | Macro F1 | Models compared |
| :---: | :---: | :---: | :---: |
| **24,799** | **92.45%** | **0.9245** | **3** |

</div>

---

## Overview

Can a fine-tuned transformer outperform classical text classifiers enough to justify its computational cost? This project compares Multinomial Naive Bayes, Linear SVM and BERT using shared IMDb data splits, with statistical significance testing, interpretability and linguistic error analysis.

## Methodology

```mermaid
flowchart TD
    A[IMDb movie reviews] --> B[HTML cleaning and deduplication]
    B --> C[Stratified train and validation split + held-out test set]
    C --> D[Negation-aware preprocessing]
    C --> E[WordPiece tokenization]
    D --> F[TF-IDF unigrams and bigrams]
    F --> G[Multinomial Naive Bayes]
    F --> H[Linear SVM]
    E --> I[Fine-tuned BERT-base]
    G --> J[Evaluation and error analysis]
    H --> J
    I --> J
    J --> K[Statistical and computational comparison]
    classDef data fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef model fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef eval fill:#fef3c7,stroke:#d97706,color:#78350f
    class A,B,C data
    class G,H,I model
    class J,K eval
```

| Classical ML | Transformer |
| --- | --- |
| TF-IDF with 50,000 features | `bert-base-uncased` (109.5M parameters) |
| Unigrams + bigrams | Maximum sequence length: 256 |
| Negator preservation and lemmatization | Dynamic padding and mixed precision |
| Linear SVM (C = 0.3) + Naive Bayes | Learning rate: 2e-5; batch size: 32 |
| Validation-based hyperparameter selection | 3 epochs; early stopping patience: 1 |

## Experimental results

<div align="center">
<img src="assets/accuracy-comparison.png" width="720" alt="Model accuracy comparison from notebook" />
</div>

| Model | Accuracy | Macro F1 | Recorded training time |
| --- | ---: | ---: | ---: |
| TF-IDF + Naive Bayes | 86.70% | 0.8669 | 32.89 s |
| TF-IDF + Linear SVM | 89.61% | 0.8961 | 33.68 s |
| **Fine-tuned BERT** | **92.45%** | **0.9245** | 870.15 s |

BERT improved accuracy by **2.84 percentage points** over SVM. An exact McNemar test on paired predictions yielded **p = 4.82 × 10⁻⁴³**, supporting a statistically significant difference.

Recorded training times use different compute resources and exclude some preprocessing and tuning costs; they are not a hardware-controlled benchmark.

### Confusion matrices

<div align="center">
<table><tr><td align="center"><b>Linear SVM</b><br><img src="assets/svm-confusion.png" width="320" alt="SVM confusion matrix"></td><td align="center"><b>BERT</b><br><img src="assets/bert-confusion.png" width="320" alt="BERT confusion matrix"></td></tr></table>
</div>

### Training and interpretability

<div align="center">
<img src="assets/bert-training.png" width="700" alt="BERT training curves" />
<img src="assets/svm-top-terms.png" width="700" alt="SVM feature weights" />
</div>

## Robustness and error analysis

| Review subset | Linear SVM | BERT |
| --- | ---: | ---: |
| Negation phrases (regex proxy) | 89.59% | **91.25%** |
| Short reviews (≤60 words) | 89.42% | **91.70%** |
| Long reviews (≥300 words) | **89.14%** | 87.25% |

- BERT performed better on the negation and short-review subsets.
- SVM performed better on long reviews; BERT's 256-token truncation is a plausible contributing factor.
- Both models struggled with some sarcastic examples.
- On the 2,000-review Pang & Lee polarity dataset, IMDb-trained SVM achieved 88.35% and BERT achieved 85.95%. This is an approximately in-domain transfer check, not independent cross-domain validation.

## Getting started

1. Open [sentiment_analysis.ipynb](sentiment_analysis.ipynb) in Google Colab (upload the downloaded notebook if needed).
2. Select **Runtime → Change runtime type → GPU**.
3. Run all cells sequentially. The notebook installs dependencies, downloads datasets, trains models and exports evaluation outputs.

## Repository structure

```text
imdb-sentiment-analysis/
├── sentiment_analysis.ipynb
├── README.md
└── assets/
    ├── accuracy-comparison.png
    ├── svm-confusion.png
    ├── naive-bayes-confusion.png
    ├── bert-confusion.png
    ├── bert-training.png
    └── svm-top-terms.png
```

## References

- [Maas et al. (2011) — Learning Word Vectors for Sentiment Analysis](https://aclanthology.org/P11-1015/)
- [Devlin et al. (2019) — BERT](https://arxiv.org/abs/1810.04805)
- Pang & Lee (2004) — A Sentimental Education.

---

<div align="center">
<sub>Natural Language Processing · Text Classification · Model Benchmarking</sub>
</div>
