"""
Authors: Tony E. Lin

Toolsets for the MolMiner.
"""
import importlib
import sys
import warnings

# suppress warnings from safe and umap
warnings.filterwarnings("ignore", message=r".*inputs is part of.*")
warnings.filterwarnings("ignore", module="umap", category=ImportWarning)

_submodules = ["docking", "features", "hyperparams", "logger", "models", "utils", "visualizer"]
_backend_exports = ("set_keras_backend", "get_keras_backend")

__all__ = [*_submodules, *_backend_exports]


def __getattr__(name: str):
    """Lazily resolve top-level subpackages and Keras backend selector helpers."""
    if name in _submodules:
        return importlib.import_module(f"mminer.{name}")
    if name in _backend_exports:
        backend_mod = importlib.import_module("mminer._backend")
        value = getattr(backend_mod, name)
        setattr(sys.modules[__name__], name, value)
        return value
    raise AttributeError(f"Module 'mminer' has no attribute '{name}'")


def __dir__() -> list[str]:
    """Return top-level attributes including lazily loaded subpackages and helpers."""
    return sorted(set(globals()) | set(_submodules) | set(_backend_exports))


if __name__ == "__main__":
    import doctest

    doctest.testmod()
