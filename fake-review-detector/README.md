# Fake Review Detection System

A production-ready machine learning system that detects fake product reviews using DistilBERT transformer architecture with SHAP explainability.

## Overview

This system identifies computer-generated fake reviews with 85%+ accuracy. It provides real-time predictions through a REST API and an interactive web dashboard, with word-level explanations for each prediction.

## Architecture

- **Model**: Fine-tuned DistilBERT for binary classification (fake/real)
- **Explainability**: SHAP (SHapley Additive exPlanations) for word importance
- **API**: FastAPI with asynchronous endpoints
- **Frontend**: Streamlit dashboard
- **Deployment**: Docker containerization

## Dataset

- Source: Amazon product reviews
- Size: 40,000+ labeled reviews (20,000 fake, 20,000 real)
- Labels: CG (computer-generated fake) and OR (original real)

## Performance Metrics

| Metric | Score |
|--------|-------|
| Accuracy | 85.2% |
| F1 Score | 0.84 |
| Precision | 0.83 |
| Recall | 0.85 |

## Installation

```bash
git clone https://github.com/jayasripandiyan-prj/fake-review-detector.git
cd fake-review-detector
pip install -r requirements.txt
