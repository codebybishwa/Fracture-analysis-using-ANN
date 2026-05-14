# Fracture Analysis of Functionally Graded Magneto Electro Elastic Materials using Artificial Neural Networks

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10-blue?style=for-the-badge&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red?style=for-the-badge&logo=pytorch)
![Machine Learning](https://img.shields.io/badge/Machine-Learning-green?style=for-the-badge)
![XIGA](https://img.shields.io/badge/XIGA-Fracture%20Mechanics-orange?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)

### AI-Driven Surrogate Modeling Framework for Fracture Prediction in FGMEE Materials

</div>

---

# 📌 Overview

This project presents a physics-informed machine learning framework for rapid fracture analysis of **Functionally Graded Magneto Electro Elastic Materials (FGMEEMs)** using **Artificial Neural Networks (ANNs)**.

Traditional numerical fracture analysis methods such as **XFEM/XIGA** provide high accuracy but are computationally expensive for large-scale parametric studies. This work develops an ANN-based surrogate model capable of predicting generalized stress intensity factors (SIFs) directly from geometric, material, and coupled-field loading parameters.

The framework combines:

- High-fidelity **XIGA-generated datasets**
- Deep neural network surrogate modeling
- Hyperparameter optimization
- Comparative analysis with tree-based ML models
- SHAP-based explainable AI for physical interpretability

---

# Objectives

- Develop a surrogate ANN model for fracture prediction in FGMEEM materials
- Replace repeated expensive XIGA simulations with fast predictions
- Capture coupled electro-magneto-mechanical fracture behavior
- Study the influence of crack geometry and material gradation
- Build a position-aware learning framework
- Compare ANN performance with Random Forest and XGBoost
- Validate physical consistency using SHAP interpretability analysis

---

# Key Features

- Physics-informed machine learning framework
- Multi-output regression for four generalized SIFs  
- Position-aware crack modeling  
- Optimizer comparison (SGD, Adam, L-BFGS)  
- Hyperparameter tuning using cross-validation  
- Comparison with Random Forest and XGBoost  
- SHAP explainability analysis  
- High accuracy with fast inference capability  

---

# Project Architecture

```text
                 ┌────────────────────┐
                 │  FGMEEM Geometry   │
                 └─────────┬──────────┘
                           │
                           ▼
                 ┌────────────────────┐
                 │ XIGA Simulations   │
                 └─────────┬──────────┘
                           │
                           ▼
                 ┌────────────────────┐
                 │ Dataset Generation │
                 └─────────┬──────────┘
                           │
                           ▼
                 ┌────────────────────┐
                 │ ANN Training       │
                 └─────────┬──────────┘
                           │
                           ▼
                 ┌────────────────────┐
                 │ Prediction of SIFs │
                 └─────────┬──────────┘
                           │
                           ▼
                 ┌────────────────────┐
                 │ SHAP Explainability│
                 └────────────────────┘
```

---

# Background

Functionally Graded Magneto Electro Elastic Materials (FGMEEMs) are advanced smart materials exhibiting coupled:

- Mechanical
- Electrical
- Magnetic

behavior.

Due to strong multi-physics coupling, fracture prediction becomes highly nonlinear and computationally demanding.

The generalized stress intensity factors predicted in this work are:

| Symbol | Description |
|---|---|
| \(K_I\) | Opening Mode Stress Intensity Factor |
| \(K_{II}\) | Sliding Mode Stress Intensity Factor |
| \(K_{IV}\) | Electric Displacement Intensity Factor |
| \(K_V\) | Magnetic Induction Intensity Factor |

---

# Mathematical Formulation

Material properties follow an exponential gradation law:

```math
P(x)=f(x)P_0
```

with:

```math
f(x)=e^{\beta x}
```

where:

- \( \beta \) → non-homogeneity parameter
- \( P_0 \) → reference material property

The ANN learns the nonlinear mapping:

```math
f_\theta : \mathbb{R}^n \rightarrow \mathbb{R}^4
```

predicting all four generalized stress intensity factors simultaneously.

---

# Dataset Generation

Three datasets were generated using high-fidelity XIGA simulations.

---

## 1️⃣ Centre Crack Dataset

Used for:
- Baseline learning
- Optimizer comparison
- Initial convergence studies

### Parameters:
- Crack length ratio
- Aspect ratio
- Crack orientation
- Electric loading
- Magnetic loading
- Material gradation

### 📷 Figure Placeholder

```markdown
![Centre Crack Geometry](images/centre_crack.png)
```

---

## 2️⃣ Left Displaced Crack Dataset

Introduces spatial asymmetry by shifting crack location.

### Purpose:
- Evaluate generalization capability
- Study geometric sensitivity

### 📷 Figure Placeholder

```markdown
![Displaced Crack Geometry](images/displaced_crack.png)
```

---

## 3️⃣ Position-Aware Dataset

Final dataset including crack position coordinates.

Additional inputs:
- \(x/L\)
- \(y/L\)

### Purpose:
- Enable prediction for arbitrary crack locations
- Improve spatial generalization

### 📷 Figure Placeholder

```markdown
![Position Aware Dataset](images/position_dataset.png)
```

---

# Machine Learning Model

## Feed Forward Neural Network (FFNN)

### Final Architecture

```text
7 → 128 → 128 → 128 → 4
```

### Activation Function
- ReLU

### Loss Function
- Mean Squared Error (MSE)

### Optimizer
- L-BFGS

### Training Strategy
- Full batch optimization
- Gradient clipping
- Kaiming initialization

---

# Hyperparameter Tuning

5-fold cross-validation was performed to select:

- Network depth
- Hidden layer width
- Optimizer configuration

### 📷 Figure Placeholder

```markdown
![Hyperparameter Heatmap](images/hyperparameter_heatmap.png)
```

---

# 🔍 Optimizer Comparison

The following optimizers were evaluated:

| Optimizer | Performance |
|---|---|
| SGD | Poor convergence |
| Adam | Moderate accuracy |
| L-BFGS | Best overall performance |

### 📷 Figure Placeholder

```markdown
![Optimizer Comparison](images/optimizer_comparison.png)
```

---

# 📊 Results

The trained ANN achieved strong predictive performance across all generalized SIFs.

| Output | R² Score |
|---|---|
| \(K_I\) | High |
| \(K_{II}\) | High |
| \(K_{IV}\) | Moderate |
| \(K_V\) | Moderate |

### Key Observations

- Mechanical modes were easier to predict
- Electromagnetic modes showed stronger nonlinear coupling
- Position-aware learning significantly improved generalization

---

# 📉 Actual vs Predicted Results

### 📷 Figure Placeholder

```markdown
![Actual vs Predicted](images/actual_vs_predicted.png)
```

---

# Comparison with Tree-Based Models

The ANN model was compared against:

- Random Forest
- XGBoost

## Observation

Tree-based models struggle with:

- smooth nonlinear mappings
- coupled multi-physics interactions
- continuously differentiable relationships

ANN significantly outperformed both baseline models.

### 📷 Figure Placeholder

```markdown
![Model Comparison](images/model_comparison.png)
```

---

# SHAP Explainability Analysis

SHAP was used for:

- Global feature importance
- Local interpretability
- Physics consistency validation

---

## Important Findings

### Mechanical Modes

Strongly influenced by:
- Crack orientation
- Crack length ratio

### Electromagnetic Modes

Strongly influenced by:
- Electric loading
- Magnetic loading
- Material gradation

---

# 📷 SHAP Visualization Placeholders

```markdown
![SHAP Beeswarm](images/shap_beeswarm.png)
```

```markdown
![SHAP Heatmap](images/shap_heatmap.png)
```

```markdown
![SHAP Waterfall](images/shap_waterfall.png)
```

---

# 📌 Error Analysis

Detailed analysis was performed for:

- Spatial error distribution
- Boundary proximity effects
- Aspect ratio sensitivity

### Key Finding

Prediction error increased for:
- higher aspect ratios
- boundary-near crack positions

---

# Future Scope

- Physics-informed neural networks (PINNs)
- Real-time fracture monitoring systems
- Integration with digital twins
- Extension to 3D fracture problems
- Experimental validation
- Active learning for adaptive dataset generation

---

# Tech Stack

| Category | Tools |
|---|---|
| Language | Python |
| ML Framework | PyTorch |
| Data Processing | NumPy, Pandas |
| Visualization | Matplotlib, Seaborn |
| Explainability | SHAP |
| Numerical Simulation | XIGA |
| Documentation | LaTeX |

---

# Repository Structure

```text
├── data/
├── models/
├── notebooks/
├── images/
├── results/
├── shap_analysis/
├── training/
├── utils/
├── README.md
├── requirements.txt
└── LICENSE
```

---

# ▶️ Usage

All code files required to reproduce the experiments, train the models, evaluate predictions, and perform SHAP-based interpretability analysis are available in this repository.

The repository also includes:

- Trained final model files (`.pkl`)
- Saved scaling vectors
- Processed datasets
- Experiment notebooks and result visualizations

These files are available inside the `final_model/` directory for direct inference and further experimentation without retraining the complete model.

```text
final_model/
├── model.pkl
├── scaler_X.pkl
├── scaler_y.pkl
└── ...
```

You can directly load the saved model and scaling vectors to:
- predict generalized stress intensity factors,
- perform evaluation,
- or extend the framework for further research.
---

# 📌 Applications

- Smart materials research
- Structural health monitoring
- Aerospace structures
- MEMS devices
- Fracture mechanics
- Rapid parametric design studies
- Multi-physics engineering systems

---

# 👨‍💻 Authors

### Ayush Soni
B.Tech Mechanical Engineering  
Indian Institute of Technology Patna

### Bishwamohan Jena
B.Tech Mechanical Engineering  
Indian Institute of Technology Patna

---

# Acknowledgements

We sincerely thank:

- **Dr. Sunil Kumar Singh**
- Department of Mechanical Engineering
- Indian Institute of Technology Patna

for their valuable guidance and support throughout the project.

---

# 📄 Citation

If you use this work, please cite:

```bibtex
@project{fgmeem_ann_2026,
  title={Fracture Analysis of Functionally Graded Magneto Electro Elastic Materials using Artificial Neural Networks},
  author={Ayush Soni and Bishwamohan Jena},
  year={2026},
  institution={Indian Institute of Technology Patna}
}
```

---

# 📜 License

MIT License

Copyright (c) 2026 Ayush Soni, Bishwamohan Jena

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.

---
