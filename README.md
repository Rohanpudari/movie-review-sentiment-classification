# Sentiment Analysis on IMDb Movie Reviews

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?style=flat-square&logo=huggingface&logoColor=black)
![Google Colab](https://img.shields.io/badge/Google%20Colab-F9AB00?style=flat-square&logo=googlecolab&logoColor=white)

## Overview

A Natural Language Processing (NLP) project that investigates the effectiveness of classical machine learning and transformer-based models for binary sentiment classification on IMDb movie reviews.

The project compares TF-IDF-based Multinomial Naive Bayes and Linear Support Vector Machine (SVM) classifiers against a fine-tuned BERT model. Beyond classification accuracy, it evaluates computational efficiency, linguistic robustness, model interpretability, and statistical significance to understand the practical trade-offs between traditional and contextual language representations.

## Dataset

The primary dataset is the **IMDb Large Movie Review Dataset**, containing 50,000 labeled movie reviews equally distributed between positive and negative sentiments.

- Duplicate removal and text normalization
- Stratified 90:10 training-validation split
- Independent test set of 24,799 reviews after deduplication
- Secondary evaluation using the Pang & Lee Polarity Dataset

## Methodology

```mermaid
flowchart TD
    A[IMDb Movie Reviews] --> B[Data Cleaning and Splitting]
    B --> C[Classical ML Pipeline]
    B --> D[Transformer Pipeline]
    C --> E[Text Preprocessing]
    E --> F[TF-IDF Vectorization]
    F --> G[Multinomial Naive Bayes]
    F --> H[Linear SVM]
    D --> I[WordPiece Tokenization]
    I --> J[BERT Fine-Tuning]
    G --> K[Performance Evaluation]
    H --> K
    J --> K
    K --> L[Statistical Testing and Error Analysis]
```

### Classical Machine Learning

- Negation-aware text preprocessing, stop-word removal and lemmatization.
- TF-IDF feature extraction using unigrams and bigrams.
- Multinomial Naive Bayes as the baseline classifier.
- Linear SVM with hyperparameter optimization and feature-weight analysis.

### Transformer-Based Learning

- Fine-tuning the pretrained `bert-base-uncased` model for binary sentiment classification.
- Contextual text representation through WordPiece tokenization and self-attention.
- Mixed-precision GPU training, dynamic padding and validation-based early stopping.

| BERT Configuration | Value |
| :--- | :--- |
| Pretrained Model | bert-base-uncased |
| Maximum Sequence Length | 256 tokens |
| Learning Rate | 2e-5 |
| Batch Size | 32 |
| Epochs | 3 |
| Weight Decay | 0.01 |

## Experimental Results

All three models were evaluated on the same held-out IMDb test set.

| Model | Accuracy | Macro F1-Score | Training Time |
| :--- | :---: | :---: | :---: |
| TF-IDF + Naive Bayes | 86.70% | 0.8669 | 32.89 s |
| TF-IDF + Linear SVM | 89.61% | 0.8961 | 33.68 s |
| Fine-tuned BERT | **92.45%** | **0.9245** | 870.15 s |

### Performance Highlights

![Accuracy](https://img.shields.io/badge/Best%20Accuracy-92.45%25-2E8B57?style=for-the-badge)
![F1 Score](https://img.shields.io/badge/Macro%20F1-0.9245-0078D4?style=for-the-badge)
![Test Samples](https://img.shields.io/badge/Test%20Samples-24%2C799-555555?style=for-the-badge)

BERT achieved a **2.84 percentage-point improvement** over Linear SVM. However, the classical models required substantially less training time, highlighting the trade-off between predictive performance and computational cost.

Training times reflect the recorded experimental environment and are not hardware-normalized benchmarks.

## Evaluation and Analysis

The evaluation extends beyond standard classification metrics to include:

- Confusion matrices, precision, recall and macro F1-score.
- Linguistic error analysis involving negation, sarcasm and mixed sentiment.
- Performance comparison across different review lengths.
- SVM feature-weight analysis for model interpretability.
- Exact McNemar significance testing on paired model predictions.
- Secondary dataset evaluation and stratified cross-validation.

## Key Findings

- Fine-tuned BERT achieved the highest overall classification accuracy and F1-score.
- Contextual representations improved performance on reviews containing negation phrases.
- Linear SVM remained a competitive alternative for resource-constrained applications.
- The exact McNemar test indicated that BERT's improvement over SVM was statistically significant (p = 4.82 × 10⁻⁴³).
- BERT performed comparatively worse on long reviews, potentially due to its 256-token input limit.
- Both approaches exhibited limitations when handling sarcasm and complex sentiment expressions.

## Tech Stack

| Category | Technologies |
| :--- | :--- |
| Programming | Python |
| Machine Learning | Scikit-learn |
| Deep Learning | PyTorch |
| NLP | NLTK, Hugging Face Transformers |
| Data Processing | Pandas, NumPy |
| Statistical Analysis | SciPy |
| Visualization | Matplotlib |
| Environment | Google Colab |

## Repository Structure

```text
imdb-sentiment-analysis/
├── sentiment_analysis.ipynb    # Implementation, training and evaluation
└── README.md                  # Project documentation
```

## Getting Started

Clone the repository:

```bash
git clone https://github.com/Rohanpudari/imdb-sentiment-analysis.git
cd imdb-sentiment-analysis
```

Alternatively, run the notebook directly using Google Colab:

1. Open Google Colab and upload `sentiment_analysis.ipynb`.
2. Navigate to **Runtime → Change runtime type**.
3. Select a GPU-enabled runtime for BERT fine-tuning.
4. Execute the notebook cells sequentially.

The notebook includes dependency installation, dataset preparation, model training, evaluation and visualization.

## Conclusion

This project demonstrates that while transformer-based models offer stronger contextual understanding and overall predictive performance, classical machine learning approaches remain viable for applications requiring computational efficiency and interpretability.

The comparative analysis provides insights into model selection based on accuracy, resource constraints and application-specific requirements.

## References

- [Learning Word Vectors for Sentiment Analysis — Maas et al. (2011)](https://aclanthology.org/P11-1015/)
- [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding — Devlin et al. (2019)](https://arxiv.org/abs/1810.04805)
- [IMDb Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/)
- [Hugging Face Transformers Documentation](https://huggingface.co/docs/transformers/)
