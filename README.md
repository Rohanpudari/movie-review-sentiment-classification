
# Sentiment Analysis on IMDb Movie Reviews

A comparative NLP benchmark evaluating classical machine learning and fine-tuned BERT for binary sentiment classification, with an emphasis on predictive performance, linguistic robustness, and computational efficiency.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-FFD21E?style=flat-square&logo=huggingface&logoColor=black)
![Colab](https://img.shields.io/badge/Google_Colab-F9AB00?style=flat-square&logo=googlecolab&logoColor=white)

[Notebook](sentiment_analysis.ipynb) · [Methodology](#methodology) · [Results](#experimental-results) · [Getting Started](#getting-started)

| Test Reviews | Best Accuracy | Macro F1 | Models Evaluated |
| :--- | :--- | :--- | :--- |
| 24,799 | 92.45% | 0.9245 | 3 |

## Overview

This project investigates whether fine-tuned transformer models offer sufficient improvements over traditional machine learning approaches to justify their computational cost.

Three classification models are evaluated using shared IMDb dataset partitions:

- **Multinomial Naive Bayes** — probabilistic text classification.
- **Linear SVM** — margin-based classification using sparse text features.
- **Fine-tuned BERT** — contextual language representation and classification.

The evaluation extends beyond accuracy to include statistical significance testing, model interpretability, linguistic error analysis, transfer performance, and computational trade-offs.

## Methodology

### Experimental Pipeline

```mermaid
flowchart TD
    A[IMDb Movie Reviews] --> B[Cleaning and Deduplication]
    B --> C[Train, Validation and Test Splits]

    C --> D[Negation-Aware Preprocessing]
    C --> E[WordPiece Tokenization]

    D --> F[TF-IDF Features]
    F --> G[Naive Bayes]
    F --> H[Linear SVM]
    E --> I[Fine-Tuned BERT]

    G --> J[Model Evaluation]
    H --> J
    I --> J

    J --> K[Statistical and Error Analysis]

    classDef data fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef model fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef eval fill:#fef3c7,stroke:#d97706,color:#78350f

    class A,B,C data
    class G,H,I model
    class J,K eval
```

### Data Preparation

- HTML tag removal and duplicate review elimination.
- Stratified training and validation split with a held-out test set.
- Negation preservation and lemmatization for classical models.
- WordPiece tokenization for BERT.

### Model Configuration

| Parameter | Classical ML | BERT |
| :--- | :--- | :--- |
| Representation | TF-IDF | Contextual embeddings |
| Feature space | 50,000 features | 109.5M model parameters |
| Input processing | Unigrams and bigrams | WordPiece tokens |
| Model | Naive Bayes, Linear SVM | `bert-base-uncased` |
| Hyperparameters | SVM C = 0.3 | Learning rate = 2e-5 |
| Sequence length | Not applicable | 256 tokens |
| Batch size | Not applicable | 32 |
| Training | Validation-based tuning | 3 epochs |
| Optimization | Hyperparameter selection | Mixed precision, dynamic padding |
| Early stopping | Not applicable | Patience = 1 |

## Experimental Results

### Model Performance

| Model | Accuracy | Macro F1 | Training Time |
| :--- | ---: | ---: | ---: |
| TF-IDF + Naive Bayes | 86.70% | 0.8669 | 32.89 s |
| TF-IDF + Linear SVM | 89.61% | 0.8961 | 33.68 s |
| **Fine-tuned BERT** | **92.45%** | **0.9245** | 870.15 s |

<img src="assets/accuracy-comparison.png" width="640" alt="Classification accuracy comparison" />

BERT achieved a **2.84 percentage point improvement** in accuracy over Linear SVM.

An exact McNemar test on paired predictions returned **p = 4.82 × 10⁻⁴³**, indicating a statistically significant difference in classification performance.

> Training times were recorded using different computational resources and exclude certain preprocessing and tuning costs. They should not be interpreted as a hardware-controlled benchmark.

### Confusion Matrices

<table>
  <tr>
    <td align="center"><b>Linear SVM</b></td>
    <td align="center"><b>Fine-Tuned BERT</b></td>
  </tr>
  <tr>
    <td>
      <img src="assets/svm-confusion.png" width="330" alt="Linear SVM confusion matrix" />
    </td>
    <td>
      <img src="assets/bert-confusion.png" width="330" alt="BERT confusion matrix" />
    </td>
  </tr>
</table>

### Training Dynamics

Training and validation curves illustrate BERT's learning behaviour during fine-tuning.

<img src="assets/bert-training.png" width="640" alt="BERT training and validation curves" />

### Model Interpretability

Linear SVM feature weights reveal the terms contributing most strongly to positive and negative sentiment predictions.

<img src="assets/svm-top-terms.png" width="640" alt="Most influential SVM features" />

## Robustness and Error Analysis

Model performance was evaluated across linguistic subsets to examine behaviour beyond aggregate accuracy.

| Review Subset | Linear SVM | BERT |
| :--- | ---: | ---: |
| Negation phrases (regex proxy) | 89.59% | **91.25%** |
| Short reviews (≤60 words) | 89.42% | **91.70%** |
| Long reviews (≥300 words) | **89.14%** | 87.25% |

### Key Observations

- **Negation handling:** BERT demonstrated stronger performance on reviews containing negation phrases.
- **Short reviews:** Contextual representations improved classification when limited textual information was available.
- **Long reviews:** Linear SVM outperformed BERT, potentially due to BERT's 256-token truncation limit.
- **Sarcasm:** Both approaches exhibited difficulties interpreting implicit and sarcastic sentiment.

### Transfer Evaluation

IMDb-trained models were additionally evaluated on the 2,000-review Pang & Lee polarity dataset.

| Model | Transfer Accuracy |
| :--- | ---: |
| Linear SVM | **88.35%** |
| Fine-tuned BERT | 85.95% |

Linear SVM demonstrated stronger transfer performance in this experiment, suggesting that higher held-out IMDb accuracy does not necessarily guarantee better generalization to another dataset.

This experiment represents an approximately in-domain transfer evaluation rather than independent cross-domain validation.

## Key Findings

- Fine-tuned BERT achieved the highest overall accuracy and macro F1 score.
- The performance improvement over Linear SVM was statistically significant.
- Classical machine learning remained competitive despite substantially lower recorded training times.
- BERT performed better on negation-based and short-review subsets.
- Linear SVM demonstrated stronger performance on long reviews and the additional transfer dataset.

The results highlight the importance of considering computational constraints, input characteristics, and generalization alongside predictive accuracy when selecting an NLP architecture.

## Limitations

- Training times were not measured under identical hardware conditions.
- BERT's maximum sequence length may discard sentiment-relevant information from longer reviews.
- Regex-based negation detection provides an approximate measure of linguistic complexity.
- Transfer evaluation is limited to a related movie review dataset.

## Technology Stack

| Category | Technologies |
| :--- | :--- |
| Programming | Python |
| Machine Learning | Scikit-learn |
| Deep Learning | PyTorch |
| NLP | Hugging Face Transformers, NLTK |
| Feature Extraction | TF-IDF, WordPiece |
| Statistical Evaluation | Exact McNemar Test |
| Environment | Google Colab |

## Getting Started

The complete experimental pipeline is available in a single Jupyter notebook.

1. Clone the repository or download `sentiment_analysis.ipynb`.
2. Open the notebook in Google Colab.
3. Navigate to **Runtime → Change runtime type → GPU**.
4. Execute all cells sequentially.

The notebook handles dependency installation, dataset preparation, model training, evaluation, and visualization generation.

## Repository Structure

```text
imdb-sentiment-analysis/
├── sentiment_analysis.ipynb
├── README.md
└── assets/
    ├── accuracy-comparison.png
    ├── naive-bayes-confusion.png
    ├── svm-confusion.png
    ├── bert-confusion.png
    ├── bert-training.png
    └── svm-top-terms.png
```

## References

1. Maas et al. (2011). [Learning Word Vectors for Sentiment Analysis](https://aclanthology.org/P11-1015/).
2. Devlin et al. (2019). [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805).
3. Pang & Lee (2004). A Sentimental Education: Sentiment Analysis Using Subjectivity Summarization Based on Minimum Cuts.

---

<sub>Natural Language Processing · Machine Learning · Transformer Fine-Tuning · Experimental Benchmarking</sub>
