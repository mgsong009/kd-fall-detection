"""CNN8 uses its own profile and the shared temporal layer construction."""

from .cnn4 import _build_temporal_cnn


def build_cnn8(profile, input_shape, class_order, seed):
    """Build the 8-layer temporal CNN; inputs are (window, channels)."""
    if profile["family"] != "temporal_cnn" or profile["depth"] != 8:
        raise ValueError("CNN8 profile required")
    return _build_temporal_cnn(profile, input_shape, class_order, seed)
