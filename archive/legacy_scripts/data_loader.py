"""Deprecated compatibility wrapper.

The PetCNN dataloader now lives in ``src.dataset.create_dataloaders`` so
that shared dataset logic stays in ``src/``.
"""

from src.dataset import create_dataloaders

__all__ = ["create_dataloaders"]
