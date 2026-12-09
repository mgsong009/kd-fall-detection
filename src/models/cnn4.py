"""Temporal CNN construction; same layer order and initialization as the reference."""


def _build_temporal_cnn(profile, input_shape, class_order, seed):
    """Stack Conv1D(+BN)+activation blocks with periodic pooling, then GAP and dense."""
    import keras

    keras.utils.set_random_seed(seed)
    layers = keras.layers
    inputs = layers.Input(shape=tuple(input_shape))
    x = inputs
    for layer in range(profile["depth"]):
        x = layers.Conv1D(
            profile["filters"],
            profile["kernel_size"],
            padding=profile["padding"],
            use_bias=profile["conv_bias"],
        )(x)
        bn = profile["batchnorm"]
        if bn["enabled"]:
            x = layers.BatchNormalization(momentum=bn["momentum"], epsilon=bn["epsilon"])(x)
        x = layers.Activation(profile["activation"])(x)
        if (layer + 1) % profile["pool_every"] == 0:
            x = layers.MaxPooling1D(
                pool_size=profile["pool_size"], padding=profile["pool_padding"]
            )(x)
    x = layers.GlobalAveragePooling1D()(x)
    model = keras.Model(
        inputs, layers.Dense(len(class_order), activation=profile["output_activation"])(x)
    )
    model.class_order = tuple(class_order)
    return model


def build_cnn4(profile, input_shape, class_order, seed):
    """Build the 4-layer temporal CNN; inputs are (window, channels)."""
    if profile["family"] != "temporal_cnn" or profile["depth"] != 4:
        raise ValueError("CNN4 profile required")
    return _build_temporal_cnn(profile, input_shape, class_order, seed)
