# MolMiner

[![MolMiner](https://img.shields.io/pypi/v/MolMiner.svg?label=MolMiner&style=flat)](https://pypi.org/project/MolMiner)
[![python](https://img.shields.io/badge/Python-3.11+-3776AB.svg?style=flat&logo=python)](https://www.python.org)
[![jupyter](https://img.shields.io/badge/Jupyter-Lab-F37626.svg?style=flat&logo=Jupyter)](https://jupyterlab.readthedocs.io/en/stable)
[![scikit-learn](https://img.shields.io/badge/scikit-1.8+-%23F7931E.svg?style=flat&logo=scikit-learn)](https://scikit-learn.org/stable/)
[![Keras](https://img.shields.io/badge/Keras-3.16.0+-%23D00000.svg?style=flat&logo=keras&logoColor=D00000)](https://keras.io)
[![pytorch](https://img.shields.io/badge/PyTorch-2.10.0+-EE4C2C.svg?style=flat&logo=pytorch)](https://pytorch.org)
[![MLX](https://img.shields.io/badge/MLX-0.32.4+-000000.svg?style=flat&logo=apple)](https://github.com/ml-explore/mlx)

MolMiner consolidates tools for small-molecule virtual screening. It includes custom scripts for data preprocessing,
molecular docking (Autodock Vina), and ML/DL model development (Scikit-Learn and Keras). Using MolMiner is optional and
was created to streamline environment setup without manually sourcing relevant Python project packages.

## Installation
MolMiner installs a light cheminformatics core by default. Additional modules can be installed if needed. 
```bash
pip install MolMiner
```

### Additional modules

| Install                            | Adds                                                                         | Usage                                                                                                                                                     |
|------------------------------------|------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------|
| `pip install MolMiner`             | rdkit, pandas, datamol, scikit-learn, splito, umap-learn, matplotlib/seaborn | fingerprints, BRICS/RECAP fragmentation, molecule drawing, chemical space (PCA/t-SNE/UMAP), clustering, plots, ROC/PR curves                              |
| `pip install "MolMiner[ml-torch]"` | torch (>=2.10.0), keras (>=3.16.0), xgboost, optuna, pydot                   | `mminer.models`, `mminer.hyperparams` using the PyTorch Keras 3 backend (macOS, Linux, Windows)                                                           |
| `pip install "MolMiner[ml-mlx]"`   | keras (>=3.16.0), keras-mlx (>=3.16.0), mlx (>=0.32.4), xgboost, optuna, pydot | `mminer.models`, `mminer.hyperparams` using the Apple MLX Keras 3 backend (Beta; Apple Silicon macOS >= 14.0 native ARM64 Metal GPU, or Linux CPU; not supported on Intel macOS or native Windows) |
| `pip install "MolMiner[ml]"`       | alias for `MolMiner[ml-torch]`                                               | backwards-compatible PyTorch ML/DL install                                                                                                                |
| `pip install "MolMiner[docking]"`  | meeko                                                                        | `mminer.docking` receptor/ligand prep, docking, RMSD, and 3D pose viewing (pair with `vina` via Pixi or Conda)                                            |
| `pip install "MolMiner[safe]"`     | safe-mol, transformers (pulls PyTorch independently of the Keras backend)    | `slicer='safe'`, `SAFEbuild`, `Draw.safe_highlight`, `Matching`                                                                                           |
| `pip install "MolMiner[all]"`      | all of the above (`ml-torch`, `ml-mlx` on supported platforms, `docking`, `safe`) | everything except AutoDock Vina (see below)                                                                                                               |

Installing additional modules at once: `pip install "MolMiner[ml-mlx,safe]"` or `pip install "MolMiner[ml-torch,safe]"`. PyTorch and MLX can coexist cleanly in the same environment depending on the workstation.

### Keras Backend Selection (`torch` vs. `mlx`)

MolMiner supports both the **PyTorch (`torch`)** and **Apple MLX (`mlx`)** as Keras 3 backends. Because Keras 3 locks 
its backend on the first `import keras`, choose a backend **before** importing `mminer.models`, `mminer.hyperparams`, 
or `keras`.

Backend resolution order:
- Explicit call to `mminer.set_keras_backend("mlx")` or `mminer.set_keras_backend("torch")` before import. 
- Automatic detection of installed packages: defaults to **`"mlx"`** when both `keras-mlx` (`mlx`) and `torch` are installed.

```python
import mminer

mminer.set_keras_backend("torch")  # or "mlx"
print(mminer.get_keras_backend())
```

### Model plots
`plot_model()` also needs the [Graphviz](https://graphviz.org/download/) `dot` binary, which pip cannot install. Install 
it with Conda (`conda install graphviz`) or a system package manager (`brew install graphviz`, `apt install graphviz`).

### Molecular Docking
Vina is **not** included in `[all]` or `[docking]`, because PyPI currently lacks wheels on macOS, Windows, and Python >= 3.13 (and fails to build from source on macOS). Instead, users need to install Vina from `conda-forge` using Pixi or Conda alongside `MolMiner[docking]`:

```bash
# Pixi
pixi add vina
pixi add --pypi "MolMiner[docking]"

# Conda
conda install -c conda-forge vina
pip install "MolMiner[docking]"
```

## Quickstart
Tutorials will be forthcoming.