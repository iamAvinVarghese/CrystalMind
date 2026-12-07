# CrystalMind AI: AI-Powered Crystal Structure Analysis and Material Property Prediction

CrystalMind AI is an empirical computational materials science research platform developed as a major-degree Data Science project. The system integrates classical machine learning regressors and deep Graph Neural Networks (GNNs) with density functional theory (DFT) datasets from the National Institute of Standards and Technology (NIST) JARVIS-DFT repository.

---

## 1. Problem Statement

Discovering novel functional materials for solid-state batteries, photovoltaics, and thermoelectric devices traditionally requires first-principles Density Functional Theory (DFT) calculations or synthesis experiments. DFT requires solving the Kohn-Sham equations numerically, scaling cubically ($\mathcal{O}(N^3)$) with the number of valence electrons. As a consequence, high-throughput crystal screening across millions of composition-structure polymorphs remains computationally prohibitive.

CrystalMind AI addresses this bottleneck by framing crystal structures as spatial, periodic graphs and stoichiometric feature vectors, providing sub-millisecond forward-pass property predictions with calibrated uncertainty bounds.

---

## 2. Key Objectives

1. **Empirical Data Pipeline**: Download and preprocess 3D crystal structures from NIST JARVIS-DFT without synthetic interpolation.
2. **Periodic Boundary Condition (PBC) Crystal Graphs**: Construct multigraph representations capturing periodic minimum images, interatomic distances, and elemental node vectors.
3. **Comprehensive Model Benchmarking**: Implement, train, evaluate, and compare ten distinct machine learning and deep GNN architectures on identical composition-stratified splits.
4. **Leak-Free Model Selection**: Select optimal production estimators strictly via validation split performance ($\text{MAE}_{\text{val}}$) to prevent test split leakage.
5. **Calibrated Uncertainty Bounds**: Quantify $1\sigma$ prediction variance using ensemble trees and residual error modeling.
6. **Publication-Grade Reporting**: Export cryptographic audit trails, technical PDF reports, and research CSV datasets.

---

## 3. Dataset Information & Download

- **Primary Source**: NIST JARVIS-DFT 3D Database (`jdft_3d`)
- **Official Portal**: https://jarvis.nist.gov/jarvisdft
- **Dataset Archive**: `jdft_3d-9-24-2025.json.zip` (~48.4 MB)
- **Local Storage Path**: `data/raw/` (Original raw data preserved separately from processed artifacts)
- **Curated Dataset**: `data/processed/jarvis_3d_processed.csv` (Synchronized with SQLite `crystalmind.db`)

### Physical Targets & Units
1. **Formation Energy per Atom**: $\text{eV/atom}$ (OptB88vdW DFT)
2. **Band Gap**: $\text{eV}$ (OptB88vdW DFT)
3. **Energy Above Convex Hull**: $\text{eV/atom}$ (Thermodynamic stability threshold)
4. **Bulk Modulus ($K_{VRH}$)**: $\text{GPa}$ (Voigt-Reuss-Hill elastic average)
5. **Shear Modulus ($G_{VRH}$)**: $\text{GPa}$ (Voigt-Reuss-Hill elastic average)

---

## 4. System Architecture

```
[CIF / JID Input] ──> [Pymatgen CifParser & SpaceGroup Analyzer]
                               │
       ┌───────────────────────┴───────────────────────┐
       ▼                                               ▼
[Stoichiometric Descriptors]             [PBC Crystal Graph Generator]
 (Atomic mass, radius, electroneg.)       (RBF bond distances, 8-dim atom tensors)
       │                                               │
       ▼                                               ▼
[Traditional ML Models]                   [Deep Graph Neural Networks]
 - Linear Regression (Ridge L2)           - CGCNN (Crystal Graph ConvNet)
 - Random Forest Regressor                - ALIGNN (Atomistic Line Graph)
 - XGBoost Regressor                      - MEGNet (Materials Graph Net)
 - Support Vector Regression (SVR)        - SchNet (Continuous-Filter Conv)
       │                                  - M3GNet (3-Body Material Graph)
       │                                  - GAT (Atomistic Multi-Head Attention)
       └───────────────────────┬───────────────────────┘
                               ▼
            [Validation-Based Model Selector]
            (Evaluates lowest Validation MAE)
                               │
                               ▼
        [Inference Engine & 1σ Uncertainty Estimator]
                               │
       ┌───────────────────────┼───────────────────────┐
       ▼                       ▼                       ▼
[Streamlit B&W UI]     [ReportLab PDF Export]   [SQLite Audit Ledger]
```

---

## 5. The Ten Implemented Algorithms

### Traditional Machine Learning (Pymatgen Stoichiometric Features)
1. **Linear Regression (Ridge L2)**: Regularized linear mapping minimizing $\|y - Xw\|_2^2 + \alpha \|w\|_2^2$.
2. **Random Forest Regressor**: Ensemble of decorrelated decision trees using bootstrap aggregation with variance estimation.
3. **XGBoost Regressor**: Scalable tree boosting minimizing second-order Taylor approximations of the regularized loss.
4. **Support Vector Regression (SVR)**: Epsilon-insensitive margin optimization with Radial Basis Function (RBF) kernel mapping.

### Graph and Deep Learning (Periodic Atomistic Graphs)
5. **CGCNN (Crystal Graph Convolutional Neural Network)**: Encodes atom connectivity and multi-body interactions via gated convolutions and pooling.
6. **ALIGNN (Atomistic Line Graph Neural Network)**: Interleaves atom graph convolutions with line graph convolutions over bond angles.
7. **MEGNet (Materials Graph Network)**: Updates node, edge, and global state attributes through message passing blocks.
8. **SchNet**: Continuous-filter convolutions utilizing radial basis function expansions of interatomic distances.
9. **M3GNet**: Incorporates 3-body geometric tensors and angular dependencies for material property forecasting.
10. **GAT (Graph Attention Network)**: Multi-head self-attention mechanisms assigning learnable weights to atomic neighbors.

---

## 6. Installation & Execution

### Prerequisites
- Python 3.10 to 3.13
- Git

### Installation
```powershell
# Clone repository
git clone https://github.com/your-username/CrystalMind.git
cd CrystalMind

# Install dependencies
pip install -r requirements.txt
```

### Running the Application
```powershell
streamlit run app.py
```
Access the application at `http://localhost:8501`.

### Running Automated Test Suite
```powershell
python -m unittest discover -s tests -p "test_*.py"
```

---

## 7. Model Training Instructions

To re-train all models across physical targets using composition-stratified splits:
```powershell
python models/train_all.py
```
Checkpoints will be serialized to `models/checkpoints/` and recorded in `models/registry.json` and SQLite database `database/crystalmind.db`.

---

## 8. Limitations & Scope

1. **Theoretical DFT Ground Truth**: Target labels reflect Density Functional Theory (PBE/OptB88vdW) calculations, not experimental values at non-zero temperatures.
2. **Ideal Periodic Crystals**: Structures assume periodic boundary conditions and complete occupancy; amorphous materials, point defects, and surface reconstructions are currently out of scope.
3. **Computational Proxy Disclaimer**: Predictions are computational approximations and do not substitute for physical syntheses or laboratory characterization.

---

## 9. References (Chicago Author-Date)

- Choudhary, Kamal, Kevin F. Garrity, Andrew C. E. Reid, Brian DeCost, Francesca Zhou, et al. 2020. "The Joint Automated Repository for Various Integrated Simulations (JARVIS) for Materials Discovery." *NPJ Computational Materials* 6 (1): 1–13. https://doi.org/10.1038/s41524-020-00440-1.
- Choudhary, Kamal, and Brian DeCost. 2021. "Atomistic Line Graph Neural Network for Improved Materials Property Predictions." *NPJ Computational Materials* 7 (1): 185. https://doi.org/10.1038/s41524-021-00650-1.
- Chen, Chi, Weike Ye, Yunxing Zuo, Chen Zheng, and Shyue Ping Ong. 2019. "Graph Networks as a Universal Machine Learning Framework for Molecules and Crystals." *Chemistry of Materials* 31 (9): 3564–3572. https://doi.org/10.1021/acs.chemmater.9b01294.
- Chen, Chi, and Shyue Ping Ong. 2022. "A Universal Graph Neural Network for Materials Across the Periodic Table." *Nature Computational Science* 2 (11): 718–728. https://doi.org/10.1038/s43588-022-00349-3.
- Ong, Shyue Ping, William Davidson Richards, Anubhav Jain, Geoffroy Hautier, Michael Kocher, Shreyas Cholia, Dan Gunter, Vincent L. Chevrier, Kristin A. Persson, and Gerbrand Ceder. 2013. "Python Materials Genomics (pymatgen): A Robust, Open-Source Python Library for Materials Analysis." *Computational Materials Science* 68: 314–319. https://doi.org/10.1016/j.commatsci.2012.10.028.
- Schütt, Kristof T., Huziel E. Sauceda, P.-J. Kindermans, Alexandre Tkatchenko, and Klaus-Robert Müller. 2018. "SchNet – A Deep Learning Architecture for Molecules and Materials." *The Journal of Chemical Physics* 148 (24): 241722. https://doi.org/10.1063/1.5019779.
- Veličković, Petar, Guillem Cucurull, Arantxa Casanova, Adriana Romero, Pietro Liò, and Yoshua Bengio. 2018. "Graph Attention Networks." In *International Conference on Learning Representations (ICLR)*.
- Xie, Tian, and Jeffrey C. Grossman. 2018. "Crystal Graph Convolutional Neural Networks for an Accurate and Interpretable Prediction of Material Properties." *Physical Review Letters* 120 (14): 145301. https://doi.org/10.1103/PhysRevLett.120.145301.
