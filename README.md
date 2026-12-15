# Understand PMOS

**Live Streamlit App:** [https://understand-pmos.streamlit.app/](https://understand-pmos.streamlit.app/)

---

## Problem & Proposed Solution
PMOS is a common, lifelong hormonal and metabolic disorder affecting roughly 1 in 8 women of reproductive age, or more than 170 million women worldwide. It is driven by an interplay between insulin resistance, excess androgen production, and ovarian dysfunction.
Many women are left undiagnosed, and are left to deal with this hazardous condition on thier own.The previous name suggested a purely ovarian problem. The new name reflects that PMOS affects multiple organ systems and carries long-term risks for type 2 diabetes, cholesterol problems, high blood pressure, and endometrial disease.

**Proposed Solution :** Interactive educational overview of PMOS (Poly Metabolic Ovarian Syndrome), clinical factor explorer, model insights, and ML risk estimator.
- Before diagnosing a issue it's important that we understand what our body is going through Understand pmos is a interactive webapp that explains the condition in simple words, state its major sysmptoms and major risk indicators.Explore clinical factors and provide an educational (non-clinical) ML risk indicator.
## Overview & Project Structure

An interactive Streamlit web applicationto educate users on **PMOS (Polyendocrine Metabolic Ovarian Syndrome)**, explore clinical factors and feature distributions, inspect `RandomForestClassifier` evaluation and permutation importance, and provide an educational (non-clinical) ML risk indicator.

- `app.py` — Streamlit application (`Understand PMOS` landing page and `PMOS Diagnosis` explorer & predictor)
- `data.csv` — Processed dataset (`1,000` rows × `6` columns) with target column renamed from `PCOS_Diagnosis` to `PMOS_Diagnosis`
- `pcos_dataset.csv` — Original tabular dataset
- `Factor_Effecton Pmos.csv` — Clinical factor explanations (`Age`, `BMI`, `Menstrual irregularity`, `Testosterone level`, `Antral follicle count (AFC)`)
- `assets/` — Extracted visualizations from `Pmos_diagnosis.ipynb`
- `requirements.txt` — Python dependencies for deployment

> **Disclaimer:** This application is for educational and informational purposes only and is **not** a clinical diagnostic test.

---

## Dataset Source

- Tabular dataset (`pcos_dataset.csv`, `1,000` records, target renamed `PCOS_Diagnosis` → `PMOS_Diagnosis` in `data.csv`) — https://www.kaggle.com/datasets/samikshadalvi/pcos-diagnosis-dataset
---

## Author

Khadija Faisal

## Contact

- **Email:** *khadijafaysal444@gmail.com*
- **GitHub:** *https://github.com/khadijja1*
- **linkedin:** *https://linkedin.com/in/khadijjafaisal*

---

