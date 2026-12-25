"""Counterfactual prediction in panel data via tailored pretraining."""

from .model import ATTResult, PanelFormer, estimate_att

__all__ = ["ATTResult", "PanelFormer", "estimate_att"]
__version__ = "0.1.0"
