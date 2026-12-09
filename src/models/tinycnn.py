"""TinyCNN performs the sensor/time axis transformation inside the model."""


def build_tinycnn(profile, input_shape, class_order, seed):
    import keras

    if profile["family"] != "sensor_temporal_cnn":
        raise ValueError("TinyCNN profile required")
    keras.utils.set_random_seed(seed)
    layers = keras.layers
    inputs = layers.Input(shape=tuple(input_shape))
    x = inputs
    width, channels = input_shape
    x = layers.Permute((2, 1))(x)
    x = layers.Reshape((channels, width, 1))(x)
    x = layers.Conv2D(
        profile["filters"],
        (1, profile["temporal_kernel"]),
        padding=profile["temporal_padding"],
        activation=profile["activation"],
        use_bias=profile["conv_bias"],
    )(x)
    x = layers.Conv2D(
        profile["filters"],
        (channels, 1),
        padding=profile["sensor_padding"],
        activation=profile["activation"],
        use_bias=profile["conv_bias"],
    )(x)
    x = layers.GlobalAveragePooling2D()(x)
    model = keras.Model(
        inputs, layers.Dense(len(class_order), activation=profile["output_activation"])(x)
    )
    model.class_order = tuple(class_order)
    return model
