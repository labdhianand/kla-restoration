from __future__ import annotations

from kla_restore.models.recent_sr import (
    ABAIRSR,
    AdaIRSR,
    ATDSR,
    DATSR,
    FFTFormerSR,
    GRLSR,
    HATSR,
    MambaIRSR,
    MambaIRv2SR,
    PromptIRSR,
    SRFormerSR,
)
from kla_restore.models.dual_expert_sr import DualExpertSR
from kla_restore.models.residual_sr import ResidualSR
from kla_restore.models.unet_sr import UNetSR


MODEL_REGISTRY = {
    "residual_sr": ResidualSR,
    "unet_sr": UNetSR,
    "hat_sr": HATSR,
    "srformer_sr": SRFormerSR,
    "dat_sr": DATSR,
    "grl_sr": GRLSR,
    "fftformer_sr": FFTFormerSR,
    "promptir_sr": PromptIRSR,
    "adair_sr": AdaIRSR,
    "mambair_sr": MambaIRSR,
    "mambairv2_sr": MambaIRv2SR,
    "atd_sr": ATDSR,
    "abair_sr": ABAIRSR,
    "dual_expert_sr": DualExpertSR,
}


def build_model(name: str, **kwargs):
    if name not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model: {name}")
    return MODEL_REGISTRY[name](**kwargs)
