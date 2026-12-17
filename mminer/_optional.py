"""
Helpers for importing optional dependencies that live behind a pip extra.

MolMiner defaults to a light base install. Heavier dependencies are opt-in extras. Modules will be imported lazily
through :func:`require`, so a base install can still use everything that does not need them.
"""
import importlib
from io import StringIO
import sys
from types import ModuleType
from typing import Any

__all__ = ["require", "lazy_exports", "MissingExtraError"]

# Which extra provides which distribution, for the error message.
_EXTRA_FOR_MODULE: dict[str, str] = {
    "safe": "safe",
    "transformers": "safe",
    "torch": "ml-torch",
    "keras_mlx": "ml-mlx",
    "mlx": "ml-mlx",
    "keras": "ml-torch",
    "xgboost": "ml-torch",
    "optuna": "ml-torch",
    "meeko": "docking",
}

_MLX_MODULES: frozenset[str] = frozenset({"mlx", "keras_mlx"})
_SHARED_ML_MODULES: frozenset[str] = frozenset({"keras", "xgboost", "optuna"})
_ML_EXTRAS: frozenset[str] = frozenset({"ml", "ml-torch", "ml-mlx"})

# Packages that must be installed from conda-forge (via Pixi or Conda) rather than PyPI.
_CONDA_ONLY_INSTALL: dict[str, str] = {
    "vina": (
        "'vina' lacks PyPI wheels on macOS, Windows, and Python >= 3.13.\n"
        "Install it from conda-forge using Pixi or Conda:\n"
        "    pixi add vina\n"
        "    # or\n"
        "    conda install -c conda-forge vina"
    ),
}


class MissingExtraError(ImportError):
    """
    Raised when an optional dependency is used without its extra installed.
    """


def _missing_extra_error(
    module: str,
    extra: str | None = None,
    feature: str | None = None,
) -> MissingExtraError:
    """Build the install-hint error for a missing optional dependency."""
    feature = feature or module
    root = module.split(".")[0]

    if root in _CONDA_ONLY_INSTALL:
        return MissingExtraError(
            f"{feature} requires '{module}', which is not installed.\n"
            f"{_CONDA_ONLY_INSTALL[root]}"
        )

    if root in _MLX_MODULES:
        return MissingExtraError(
            f"{feature} requires the 'ml-mlx' extra, but '{module}' is not installed.\n"
            "Install it with:\n"
            '    pip install "MolMiner[ml-mlx]"\n'
            "Platform support: Apple Silicon macOS >= 14.0 (native ARM64 Python, Metal GPU) or Linux (CPU).\n"
            "Intel macOS (x86_64) and native Windows are not supported; use WSL2 Linux or the PyTorch backend:\n"
            '    pip install "MolMiner[ml-torch]"'
        )

    if root == "keras" and (extra is None or extra in _ML_EXTRAS):
        return MissingExtraError(
            f"{feature} requires an ML extra ('ml-torch' or 'ml-mlx'), but '{module}' is not installed.\n"
            "Install with the PyTorch backend (all platforms):\n"
            '    pip install "MolMiner[ml-torch]"\n'
            "Or with the Apple MLX backend (Apple Silicon macOS >= 14.0 ARM64 or Linux CPU):\n"
            '    pip install "MolMiner[ml-mlx]"'
        )

    if root in _SHARED_ML_MODULES and (extra is None or extra in _ML_EXTRAS):
        resolved_extra = extra or _EXTRA_FOR_MODULE[root]
        return MissingExtraError(
            f"{feature} requires the '{resolved_extra}' extra, but '{module}' is not installed.\n"
            "Install with the PyTorch backend (all platforms):\n"
            '    pip install "MolMiner[ml-torch]"\n'
            "Or with the Apple MLX backend (Apple Silicon macOS >= 14.0 ARM64 or Linux CPU):\n"
            '    pip install "MolMiner[ml-mlx]"'
        )

    resolved_extra = extra or _EXTRA_FOR_MODULE.get(root, root)
    return MissingExtraError(
        f"{feature} requires the '{resolved_extra}' extra, but '{module}' is not installed.\n"
        f"Install it with:\n"
        f'    pip install "MolMiner[{resolved_extra}]"'
    )


def require(
    module: str,
    extra: str | None = None,
    feature: str | None = None,
) -> ModuleType:
    """
    Import an optional dependency, muting its import-time noise.

    Some dependencies (notably ``safe-mol`` and ``umap-learn``) print to
    stdout/stderr while importing. Those streams are swapped for throwaway
    buffers during the import and restored in a ``finally`` block, so a failed
    import can never leave the caller's terminal muted.

    :param module: str
        Module name to import, e.g. ``"safe"``.
    :param extra: str | None
        Pip extra that provides it. Defaults to a built-in lookup.
    :param feature: str | None
        Human-readable name of the calling feature, used in the error message.
        Defaults to the module name.
    :return: ModuleType
        The imported module.
    :raises MissingExtraError: If the module is not installed.

    :Example:
        >>> sf = require("safe", "safe", "SAFE fragmentation")  # doctest: +SKIP
    """
    root = module.split(".")[0]
    resolved_extra = extra or _EXTRA_FOR_MODULE.get(root, root)
    feature = feature or module

    _stdout, _stderr = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = StringIO(), StringIO()
    try:
        return importlib.import_module(module)
    except ImportError as error:
        if isinstance(error, MissingExtraError):
            raise
        # A genuine error inside an installed package should surface as-is.
        if getattr(error, "name", None) not in (module, root):
            raise
        raise _missing_extra_error(module, resolved_extra, feature) from error
    finally:
        sys.stdout, sys.stderr = _stdout, _stderr


def lazy_exports(package: str, attr_map: dict[str, str]) -> tuple[Any, Any]:
    """
    Build ``__getattr__``/``__dir__`` for a subpackage that loads modules on demand.

    Importing a subpackage should not drag in every optional dependency its
    modules use, so the public names resolve lazily. A module that fails because
    its extra is not installed reports the install hint rather than a bare
    ``ModuleNotFoundError``.

    :param package: str
        Importing package name, i.e. ``__name__``.
    :param attr_map: dict[str, str]
        Mapping of public name -> submodule that defines it.
    :return: tuple[Callable, Callable]
        ``(__getattr__, __dir__)`` to assign in the package's ``__init__``.
    """

    def __getattr__(name: str) -> Any:
        module_name = attr_map.get(name)
        if module_name is None:
            raise AttributeError(f"Module '{package}' has no attribute '{name}'")
        try:
            module = importlib.import_module(f"{package}.{module_name}")
        except ImportError as error:
            if isinstance(error, MissingExtraError):
                raise
            missing = (getattr(error, "name", None) or "").split(".")[0]
            if missing in _EXTRA_FOR_MODULE or missing in _CONDA_ONLY_INSTALL:
                raise _missing_extra_error(missing, feature=name) from error
            raise
        value = getattr(module, name)
        # Cache on the package so repeat lookups skip __getattr__ entirely.
        setattr(sys.modules[package], name, value)
        return value

    def __dir__() -> list[str]:
        return sorted(attr_map)

    return __getattr__, __dir__


if __name__ == "__main__":
    import doctest

    doctest.testmod()
