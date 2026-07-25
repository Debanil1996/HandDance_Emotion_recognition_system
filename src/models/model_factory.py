"""Factory for instantiating sequence models by name."""
from __future__ import annotations

from typing import Any, Callable, Dict

import torch.nn as nn

from .lstm import LSTMModelDeb
from .gru import GRUModelDeb
from .transformer import TransformerModelDeb
from .cnn_lstm import CNNLSTMModelDeb


# Registry mapping model name -> constructor
MODEL_REGISTRY: Dict[str, Callable[..., nn.Module]] = {
    "lstm": LSTMModelDeb,
    "gru": GRUModelDeb,
    "transformer": TransformerModelDeb,
    "cnn_lstm": CNNLSTMModelDeb,
}


def list_models() -> list[str]:
    """Return the names of all registered models."""
    return sorted(MODEL_REGISTRY.keys())


def build_model(name: str, **kwargs: Any) -> nn.Module:
    """Instantiate a model by name.

    Args:
        name:     One of the keys in `MODEL_REGISTRY` (case-insensitive).
        **kwargs: Forwarded to the model constructor.

    Returns:
        A configured `nn.Module` instance.

    Raises:
        KeyError: If `name` is not a registered model.
    """
    key = name.lower().strip()
    if key not in MODEL_REGISTRY:
        available = ", ".join(list_models())
        raise KeyError(
            f"Unknown model '{name}'. Available models: {available}."
        )
    return MODEL_REGISTRY[key](**kwargs)


def register_model(name: str, constructor: Callable[..., nn.Module]) -> None:
    """Add a custom model to the registry at runtime.

    Args:
        name:        Registry key (will be lower-cased).
        constructor: A callable returning an `nn.Module`.
    """
    MODEL_REGISTRY[name.lower().strip()] = constructor