"""Registry for modular LiDAR-Image residual fusion operators."""

OPERATORS = {}


def register_operator(name):
    def decorator(cls):
        if name in OPERATORS:
            raise KeyError(f"Fusion operator '{name}' is already registered")
        OPERATORS[name] = cls
        return cls
    return decorator


def build_fusion_operator(name, c_l, c_i, c_ctx=0, **kwargs):
    if name not in OPERATORS:
        raise KeyError(f"Unknown fusion operator '{name}'. Registered: {sorted(OPERATORS.keys())}")
    return OPERATORS[name](c_l=c_l, c_i=c_i, c_ctx=c_ctx, **kwargs)
