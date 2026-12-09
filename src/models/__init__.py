"""Select the configured architecture; learning stays in base.py."""


def build_model(name, config, shape, seed):
    """Build the configured architecture and verify its parameter count against the profile."""
    from .base import parameter_count
    from .cnn4 import build_cnn4
    from .cnn8 import build_cnn8
    from .sequence_teachers import build_lstm, build_transformer
    from .tinycnn import build_tinycnn

    profile = config["models"][name]
    class_order = config["classes"]["names"]
    if not class_order or len(set(class_order)) != len(class_order):
        raise ValueError("Class order must be nonempty and unique")
    if name == "cnn4" and profile.get("depth") != 4 or name == "cnn8" and profile.get("depth") != 8:
        raise ValueError("Model name and depth differ")
    if profile["family"] == "sensor_temporal_cnn":
        build = build_tinycnn
    elif profile["family"] == "temporal_cnn" and profile["depth"] in (4, 8):
        build = {4: build_cnn4, 8: build_cnn8}[profile["depth"]]
    elif profile["family"] == "lstm":
        build = build_lstm
    elif profile["family"] == "transformer":
        build = build_transformer
    else:
        raise ValueError("Unsupported model profile")
    model = build(profile, shape, class_order, seed)
    if (
        model.count_params() != parameter_count(profile, shape, len(class_order))
        or model.count_params() != profile["audit_parameters"]
    ):
        raise ValueError("Actual model parameter count differs")
    return model
