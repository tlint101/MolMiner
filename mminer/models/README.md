# Models

The following modules contain wrappers for Scikit-Learn, XGBoost, and Keras 3 models, as well as dataset splitting and cross-validation utilities.

Models include:

- Logistic Regression (`lr`)
- K-Nearest Neighbors (`knn`)
- Random Forest (`rf`)
- C-Support Vector (`svc`)
- XGBoost (`xgb`)
- Keras 3 MLP (`mlp`, supporting both PyTorch `torch` and Apple MLX `mlx` backends)

## Keras 3 Dual-Backend Support (`torch` / `mlx`)

`mminer.models.Keras` supports Keras 3.16.0+ with either the `torch` (`MolMiner[ml-torch]`) or `mlx` (`MolMiner[ml-mlx]`) backend:

- **Backend selection:** Call `mminer.set_keras_backend("mlx")` or `mminer.set_keras_backend("torch")` (or set `KERAS_BACKEND` in your environment) **before** importing `mminer.models.Keras` or `keras`. When unset, MolMiner auto-detects installed backends and defaults to `"mlx"` when both `keras-mlx` and `torch` are installed.
- **Cross-backend loading:** Use `Keras().load_model(path, compile=False)` for cross-backend inference; calling `load_model()` with `compile=True` on a legacy `.keras` file referencing an uninstalled backend's optimizer automatically warns and retries with `compile=False`.
