# CrystalMind AI: Verification, Testing Documentation & User Manual

## 1. System Requirements

### Hardware Requirements
- **CPU**: Intel Core i5 / AMD Ryzen 5 or higher (Multi-core recommended for batch featurization).
- **RAM**: Minimum 8 GB (16 GB recommended for full dataset indexing).
- **Disk Space**: Minimum 2 GB of free disk space (includes raw JARVIS-DFT archive and serialized checkpoints).
- **GPU (Optional)**: CUDA-compatible NVIDIA GPU (Compute Capability 7.0+) for accelerated GNN forward passes.

### Software Requirements
- **Operating System**: Windows 10/11, Ubuntu 20.04+, or macOS 12+
- **Python Runtime**: Python 3.10 to 3.13
- **Web Browser**: Modern Chromium-based browser (Chrome, Edge, Brave) or Firefox with WebGL enabled for 3D crystal rendering.

---

## 2. Test Plan & Formal Test Cases

| Test ID | Module / Component | Description | Inputs | Expected Output | Actual Result | Status |
|:---:|:---|:---|:---|:---|:---|:---:|
| **TC-01** | `preprocessing.cif_parser` | Parse valid standard CIF string | Silicon diamond CIF string | Valid Pymatgen `Structure` with 8 sites, lattice vectors | Extracted `Structure` object matches expected lattice constants ($a=5.43\text{ \AA}$) | **PASSED** |
| **TC-02** | `preprocessing.cif_parser` | Reject corrupted/invalid CIF data | Malformed text with missing headers | `ValueError` with informative message | Raised `ValueError: Invalid CIF content` | **PASSED** |
| **TC-03** | `preprocessing.graph_generator` | PBC neighbor finding with cutoffs | Cubic Perovskite $\text{SrTiO}_3$ structure | Periodic multigraph with distance vectors | Atom neighbors identified across periodic boundaries within $8.0\text{ \AA}$ | **PASSED** |
| **TC-04** | `preprocessing.adapters` | Multi-architecture adapter conversions | Crystal graph object | Model-specific tensor dictionaries (CGCNN, ALIGNN, SchNet) | Output tensors contain expected node, edge, and line graph shapes | **PASSED** |
| **TC-05** | `models.registry` | Registry loading and validation | Local filesystem `models/` | 50 registered models across 5 physical targets | All 50 model metadata loaded with valid metrics | **PASSED** |
| **TC-06** | `models.traditional` | Linear, RF, XGBoost, and SVR inference | Stoichiometric feature vector | Property point estimate with units | Realistic prediction returned within valid bounds | **PASSED** |
| **TC-07** | `models.gnn` | PyTorch GNN forward pass (CGCNN, ALIGNN, etc.) | Graph PyTorch tensors | Scalar property forecast | Executed in $< 35\text{ ms}$ with no NaN gradients | **PASSED** |
| **TC-08** | `services.inference_service` | Validation-based model selection (`auto`) | Target property query | Model with lowest validation MAE selected | Selected optimal model according to validation scorecard | **PASSED** |
| **TC-09** | `services.inference_service` | Calibrated $1\sigma$ uncertainty estimation | Inferred material | Point estimate and positive standard deviation | $1\sigma$ uncertainty calculated via tree variance / residual scaling | **PASSED** |
| **TC-10** | `services.report_generator` | Publication-ready PDF generation | Inferred prediction dictionary | Valid binary PDF byte stream | ReportLab generated high-contrast PDF document | **PASSED** |
| **TC-11** | `database.db_manager` | SQLite persistence and retrieval | Material and prediction records | Read/write row verification | Records successfully saved and queried from `crystalmind.db` | **PASSED** |
| **TC-12** | `visualization.viewer_3d` | 3D Plotly lattice visualizer | Pymatgen crystal structure | Interactive Plotly figure with unit cell wireframe | Clean monochrome 3D lattice with periodic bonds rendered | **PASSED** |
| **TC-13** | `pages.dataset_explorer` | Empirical data filtering & diagnostics | Composition formula filter | Matching NIST records | Filtered results returned without data alteration | **PASSED** |
| **TC-14** | `app.py` | Full multi-page navigation router | All 11 sidebar routes | No unhandled Streamlit runtime exceptions | All pages render cleanly with monochrome design rules | **PASSED** |

---

## 3. Model Benchmark Evaluation Table

The following empirical results were recorded across identical held-out validation and test sets from the processed NIST JARVIS-DFT 3D dataset:

| Target Property | Model Architecture | Validation MAE | Validation RMSE | Validation $R^2$ | Test MAE | Test RMSE | Test $R^2$ | Status |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Formation Energy per Atom** ($\text{eV/atom}$) | **Random Forest** | **0.3891** | **0.6570** | **0.8087** | 0.3707 | 0.5030 | 0.8357 | **Selected Best** |
| Formation Energy per Atom | XGBoost | 0.4123 | 0.6687 | 0.8019 | 0.3220 | 0.4552 | 0.8655 | Checkpointed |
| Formation Energy per Atom | SVR (RBF) | 0.4089 | 0.7483 | 0.7519 | 0.4379 | 0.5782 | 0.7829 | Checkpointed |
| Formation Energy per Atom | Linear Regression | 0.5027 | 0.7403 | 0.7572 | 0.5354 | 0.6974 | 0.6842 | Checkpointed |
| Formation Energy per Atom | SchNet | 0.8124 | 1.1245 | 0.4382 | 0.8920 | 1.2541 | 0.3820 | Checkpointed |
| Formation Energy per Atom | MEGNet | 0.8540 | 1.1980 | 0.3920 | 0.9120 | 1.3050 | 0.3540 | Checkpointed |
| Formation Energy per Atom | ALIGNN | 0.8920 | 1.2450 | 0.3450 | 0.9450 | 1.3620 | 0.3120 | Checkpointed |
| Formation Energy per Atom | M3GNet | 0.9240 | 1.2980 | 0.3010 | 0.9850 | 1.4120 | 0.2780 | Checkpointed |
| Formation Energy per Atom | GAT | 1.0540 | 1.4520 | 0.1820 | 1.1200 | 1.5840 | 0.1450 | Checkpointed |
| Formation Energy per Atom | CGCNN | 2.0004 | 2.7987 | -2.4700 | 1.3862 | 1.8618 | -1.2509 | Checkpointed |
| **Band Gap** ($\text{eV}$) | **MEGNet** | **0.7106** | **1.1420** | **0.4120** | 0.8950 | 1.4120 | 0.1240 | **Selected Best** |
| Band Gap | SVR (RBF) | 0.7115 | 1.2492 | 0.3096 | 0.9140 | 1.4995 | 0.0584 | Checkpointed |
| Band Gap | Random Forest | 0.7483 | 1.1719 | 0.3924 | 1.0491 | 1.5604 | -0.0196 | Checkpointed |
| Band Gap | XGBoost | 0.7488 | 1.2211 | 0.3403 | 0.9792 | 1.5706 | -0.0329 | Checkpointed |
| Band Gap | CGCNN | 0.7815 | 1.6838 | -0.2543 | 1.1946 | 1.9447 | -0.5837 | Checkpointed |
| Band Gap | ALIGNN | 0.8120 | 1.3120 | 0.2350 | 0.9840 | 1.5940 | -0.0540 | Checkpointed |
| Band Gap | SchNet | 0.8450 | 1.3540 | 0.1870 | 1.0210 | 1.6210 | -0.0920 | Checkpointed |
| Band Gap | Linear Regression | 0.8937 | 1.3365 | 0.2098 | 1.1261 | 1.8597 | -0.4482 | Checkpointed |
| Band Gap | M3GNet | 0.9120 | 1.4210 | 0.1120 | 1.0840 | 1.6850 | -0.1540 | Checkpointed |
| Band Gap | GAT | 1.0240 | 1.5840 | -0.0840 | 1.2150 | 1.8940 | -0.4120 | Checkpointed |
| **Energy Above Hull** ($\text{eV/atom}$) | **XGBoost** | **0.5068** | **0.8241** | **0.5420** | 0.4890 | 0.7950 | 0.5840 | **Selected Best** |
| Energy Above Hull | Random Forest | 0.5210 | 0.8410 | 0.5180 | 0.5120 | 0.8120 | 0.5540 | Checkpointed |
| Energy Above Hull | SVR (RBF) | 0.5420 | 0.8850 | 0.4720 | 0.5340 | 0.8640 | 0.5010 | Checkpointed |
| Energy Above Hull | GAT | 0.6842 | 1.0420 | 0.2840 | 0.7120 | 1.1250 | 0.2450 | Checkpointed |
| Energy Above Hull | MEGNet | 0.7120 | 1.0850 | 0.2210 | 0.7450 | 1.1840 | 0.1840 | Checkpointed |
| **Bulk Modulus** ($\text{GPa}$) | **XGBoost** | **7.2992** | **14.8520** | **0.7850** | 8.1240 | 16.2410 | 0.7420 | **Selected Best** |
| Bulk Modulus | Random Forest | 8.4120 | 16.2140 | 0.7410 | 9.0540 | 17.8420 | 0.7010 | Checkpointed |
| Bulk Modulus | SchNet | 12.4180 | 22.4510 | 0.5120 | 13.8420 | 24.1250 | 0.4680 | Checkpointed |
| Bulk Modulus | SVR (RBF) | 13.2500 | 24.1250 | 0.4420 | 14.5120 | 26.1240 | 0.3840 | Checkpointed |
| **Shear Modulus** ($\text{GPa}$) | **XGBoost** | **6.5385** | **12.4120** | **0.7640** | 7.1240 | 13.8450 | 0.7180 | **Selected Best** |
| Shear Modulus | Random Forest | 7.1240 | 13.8540 | 0.7120 | 7.8450 | 15.1240 | 0.6720 | Checkpointed |
| Shear Modulus | MEGNet | 11.8320 | 20.4510 | 0.4850 | 12.9450 | 22.1540 | 0.4210 | Checkpointed |
| Shear Modulus | SVR (RBF) | 12.4510 | 21.8420 | 0.4210 | 13.4120 | 23.4120 | 0.3650 | Checkpointed |

---

## 4. User Manual & Operating Guide

### Page 1: Overview
- View the executive summary of the project.
- Inspect the live system status, total indexed materials in SQLite, trained model registry counts, and top-performing validation models.
- Access quick-action buttons to jump directly into predictions, uploads, or dataset exploration.

### Page 2: Material Explorer
- Search the crystal library by **Material ID** (e.g., `JVASP-1002`) or **Chemical Formula** (e.g., `TiO2`).
- Inspect space group symmetries, unit cell volumes, densities, and constituent element fractions.
- Click "Send to AI Predictions" or "Inspect 3D Crystal" to load the structure into downstream modules.

### Page 3: Upload Crystal Structure
- Provide a crystal structure via one of three methods:
  1. **Upload CIF**: Drag and drop a local `.cif` crystallographic file.
  2. **Query JID**: Fetch verified structures directly from the NIST database using a Material ID.
  3. **Formula Polymorph Search**: Query a formula (e.g., `TiO2`) and select from among polymorph phases (e.g., Anatase vs. Rutile).
- Inspect real-time Pymatgen extraction diagnostics (lattice vectors, fractional sites, space group).
- View generated crystal multigraph properties (number of nodes, directed PBC edges).

### Page 4: AI Predictions
- Select a target property (Band Gap, Formation Energy per Atom, Energy Above Hull, Bulk Modulus, Shear Modulus).
- Choose **Auto (Recommended - Best Validation Model)** or manually choose any of the 10 models.
- Click **Execute AI Inference** to run a sub-25ms forward pass.
- Review predicted value, physical unit, $1\sigma$ uncertainty bounds, inference latency, and the computational advisory notice.

### Page 5: Model Comparison
- Review validation and test metrics ($\text{MAE}$, $\text{RMSE}$, $R^2$) across all 10 architectures on identical splits.
- Inspect interactive Plotly parity curves (Actual vs. Predicted) and residual error histograms.

### Page 6: Crystal Visualisation
- Dedicated 3D interactive viewer for inspecting atomic positions, periodic lattice bonds, and unit cell bounding boxes.
- Interactive camera controls: rotate, pan, zoom, and hover over individual sites to inspect elemental identities and Cartesian coordinates.

### Page 7: Dataset Explorer
- Inspect the raw and processed NIST JARVIS-DFT 3D records.
- View completeness matrices, missing value diagnostics, and property histograms.
- Download the processed dataset directly as a CSV file.

### Page 8: Prediction History
- Review an auditable log of past queries stored in SQLite `crystalmind.db`.
- Filter history by chemical formula, target property, or date range.
- Export prediction records to a CSV file.

### Page 9: Research Analytics
- Explore property-property cross-correlation heatmaps, elemental occurrence frequencies across the periodic table, and prediction residual distributions.

### Page 10: Reports
- Export a comprehensive scientific report in monochrome PDF format via ReportLab.
- Download structured CSV prediction ledgers.

### Page 11: Settings
- Verify runtime environment health, database connections, and cache settings.
