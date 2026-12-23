"""Locate and import the authors' code and weights.

UniShape has no licence, so its code is not copied here. The root folder comes from
the ``model_dir`` parameter or the environment variable ``SHAPE_FM_DIR``:

    <root>/unishape/models/{networks,unishapemodel_finetune}.py
    <root>/unishape/pretrained_model_ckpt/unishape_checkpoint_finetune.pth
    <root>/vqshape/vqshape/{model,networks}.py
    <root>/vqshape/checkpoints/<checkpoint>/VQShape.ckpt
"""

__maintainer__ = []
__all__ = ["external_root", "load_unishape_class", "load_vqshape_class"]

import contextlib
import importlib.util
import os
import sys
import types
from pathlib import Path

ENV_VAR = "SHAPE_FM_DIR"


def external_root(model_dir=None):
    """Return the folder holding the ``unishape`` and ``vqshape`` checkouts."""
    root = model_dir or os.environ.get(ENV_VAR)
    if not root:
        raise ValueError(f"Set model_dir or the environment variable {ENV_VAR}.")
    root = Path(root).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"{root} does not exist")
    return root


def _load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def _package(name):
    package = types.ModuleType(name)
    package.__path__ = []
    sys.modules[name] = package


def _light_dependencies():
    """Stand-ins for the few names UniShape takes from fastai and timm.

    ``Module`` calls ``nn.Module.__init__`` before the subclass's own; ``noop`` is
    the identity; ``init_linear`` and ``trunc_normal_`` only set starting weights.
    The real packages are not needed.
    """
    from torch import nn

    class _PreInit(type):
        def __call__(cls, *args, **kwargs):
            obj = cls.__new__(cls)
            nn.Module.__init__(obj)
            obj.__init__(*args, **kwargs)
            return obj

    class Module(nn.Module, metaclass=_PreInit):
        def __init__(self):
            pass

    def init_linear(m, act_func=None, init="auto", bias_std=0.01):
        if getattr(m, "bias", None) is not None:
            nn.init.normal_(m.bias, 0, bias_std)

    basics = types.ModuleType("fastai.basics")
    basics.Module = Module
    basics.noop = lambda x=None, *args, **kwargs: x
    basics.init_linear = init_linear
    basics.__all__ = ["Module", "noop", "init_linear"]
    layers = types.ModuleType("timm.models.layers")
    layers.trunc_normal_ = nn.init.trunc_normal_
    return {
        "fastai": types.ModuleType("fastai"),
        "fastai.basics": basics,
        "timm": types.ModuleType("timm"),
        "timm.models": types.ModuleType("timm.models"),
        "timm.models.layers": layers,
    }


@contextlib.contextmanager
def _modules(replacements):
    saved = {k: sys.modules.get(k) for k in replacements}
    sys.modules.update(replacements)
    try:
        yield
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def load_unishape_class(root):
    """Return the authors' fine-tuning ``UniShapeModel`` class."""
    folder = Path(root) / "unishape" / "models"
    name = "_external_unishape"
    if f"{name}.unishapemodel_finetune" not in sys.modules:
        _package(name)
        with _modules(_light_dependencies()):
            _load_file(f"{name}.networks", folder / "networks.py")
            _load_file(
                f"{name}.unishapemodel_finetune", folder / "unishapemodel_finetune.py"
            )
    return sys.modules[f"{name}.unishapemodel_finetune"].UniShapeModel


def load_vqshape_class(root):
    """Return the authors' ``VQShape`` class."""
    folder = Path(root) / "vqshape" / "vqshape"
    if "vqshape.model" not in sys.modules:
        _package("vqshape")
        _load_file("vqshape.networks", folder / "networks.py")
        _load_file("vqshape.model", folder / "model.py")
    return sys.modules["vqshape.model"].VQShape
