# MSAGE: Memory-Scaled Adaptive Gradient Estimator

## Paper Summary

This repository contains the source code  and scripts for full experimental environment used to generate the results presented in the paper:

**"MSAGE: Memory-Scaled Adaptive Gradient Estimator for Efficient Deep Learning Optimization"**

MSAGE is a novel adaptive optimization algorithm designed to significantly **reduce the per-parameter memory overhead** associated with traditional adaptive methods (like Adam or RMSprop) while maintaining fast convergence and achieving competitive generalization performance. Our approach uses a memory-efficient scaling technique for the momentum and variance state, making it particularly useful for training **large-scale models** on memory-constrained hardware. The core contribution is to enable adaptive optimization on tasks where memory was previously the bottleneck.

-----

##  Instructions to Compile LaTeX and Run Key Experiments

### 1\. Compiling the Paper (LaTeX)

The paper is written using the standard JMLR style file.

1.  **Dependencies:** Ensure you have a working LaTeX distribution (e.g., TeX Live or MiKTeX) and the `biblatex` package installed.
2.  **Navigate:** Open your terminal in the `paper/` directory.
3.  **Compile:** Run the following commands to compile the PDF:
    ```bash
    pdflatex msage_paper.tex
    bibtex msage_paper
    pdflatex msage_paper.tex
    pdflatex msage_paper.tex
    ```
    *The multiple runs are necessary to correctly resolve all cross-references (tables, figures, sections) and the bibliography.*
4.  **Output:** The final paper will be generated as `msage_paper.pdf`.

-----

### 2\. Running Key Experiments (Python)

All experiments can be executed using the main scripts provided in the `tests/` directory.

#### A. Tabular Experiment

This reproduces the results in the paper related to memory overhead and baseline performance on the Adult Income dataset.

  **Command:**
    ```bash
    python tests/pytest_adult.py
    ```

#### B. Image Classification

This reproduces the core convergence and accuracy results on CIFAR-100 using a ResNet-18 model (Section 4.2).

  **Command:**
    ```bash
    python tests/pytest_mnnist.py
    ```.

-----

## 💾 Version / Dependency Information

The code was tested and developed using the following versions. We recommend using a virtual environment (`conda` or `venv`) for reproducibility.

### Environment Setup

```bash
# Create a new environment
conda create -n msage-env python=3.13
conda activate msage-env
```

### Key Dependencies

| Dependency | Version Used |
| :--- | :--- |
| **Python** | 3.9.x |
| **PyTorch** | 2.0.1 or higher |
| **Torchvision** | 0.15.2 or higher |
| **NumPy** | 1.23.5 |
| **Pandas** | 1.5.3 |
| **Scikit-learn** | 1.2.2 |

-----

## Author Correspondence

For technical questions, bug reports, or correspondence related to the MSAGE algorithm or the paper's findings, please contact the corresponding author:

| Role | Name | Email |
| :--- | :--- | :--- |
| Corresponding Author | Abdur Rahman Ansari | `theabdur10@gmail.com` |
| Secondary Contact | Rafiya Omam | `rafiya@halalindia.co.in` |
