from models.mprnet_restorer import MPRNetRestorer
from models.nafnet_restorer import NAFNetRestorer


def build_model(name: str, **kwargs):
    registry = {
        "nafnet": NAFNetRestorer,
        "mprnet": MPRNetRestorer,
    }
    if name not in registry:
        raise KeyError(f"Unknown model: {name}")
    return registry[name](**kwargs)


__all__ = ["MPRNetRestorer", "NAFNetRestorer", "build_model"]
