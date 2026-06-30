"""Baseline sparse autoencoders for the dilution contrast."""

from .topk_sae import TopKSAE, train_topk_sae

__all__ = ["TopKSAE", "train_topk_sae"]
