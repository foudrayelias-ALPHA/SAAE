"""Dilution / capture metrics (Bhalla et al. 2026, arXiv:2604.28119)."""

from .dilution import effective_rank, support_size, detect_elbow, greedy_variance_codes

__all__ = ["effective_rank", "support_size", "detect_elbow", "greedy_variance_codes"]
