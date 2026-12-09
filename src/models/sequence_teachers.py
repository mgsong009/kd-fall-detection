"""Experiment F sequence teachers built only from serializable Keras layers."""


def build_lstm(profile, input_shape, class_order, seed):
    """Build a single-layer LSTM teacher with a softmax output."""
    import keras

    keras.utils.set_random_seed(seed)
    layers = keras.layers
    x0 = layers.Input(shape=tuple(input_shape))
    x = layers.LSTM(profile["units"], return_sequences=False)(x0)
    x = layers.Dense(len(class_order), activation="softmax")(x)
    model = keras.Model(x0, x)
    model.class_order = tuple(class_order)
    return model


def build_transformer(profile, input_shape, class_order, seed):
    """Build a Conv1D-embedded Transformer encoder teacher with average pooling."""
    import keras

    keras.utils.set_random_seed(seed)
    layers = keras.layers
    x0 = layers.Input(shape=tuple(input_shape))
    # The convolution injects local order before self-attention. All layers
    # serialize without a custom object or anonymous Lambda.
    x = layers.Conv1D(profile["width"], 3, padding="same")(x0)
    for _ in range(profile["blocks"]):
        attention = layers.MultiHeadAttention(
            num_heads=profile["heads"], key_dim=profile["width"] // profile["heads"]
        )(x, x)
        x = layers.LayerNormalization()(layers.Add()([x, attention]))
        feed = layers.Dense(profile["feedforward"], activation="relu")(x)
        feed = layers.Dense(profile["width"])(feed)
        x = layers.LayerNormalization()(layers.Add()([x, feed]))
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(len(class_order), activation="softmax")(x)
    model = keras.Model(x0, x)
    model.class_order = tuple(class_order)
    return model
