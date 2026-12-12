"""TensorFlow / Keras CNN architectures for Traffic Sign Classification."""

from __future__ import annotations

from typing import Tuple

from src.config import IMG_SIZE, LEARNING_RATE, NUM_CHANNELS, ensure_writable_keras_home

ensure_writable_keras_home()
import tensorflow as tf  # noqa: E402
from tensorflow.keras import layers, models, regularizers  # noqa: E402


def _add_conv_block(
    x: tf.Tensor,
    filters: int,
    dropout_rate: float,
    weight_decay: float = 1e-4,
) -> tf.Tensor:
    """Apply two 3x3 Conv-BN-ReLU layers followed by 2x2 MaxPooling and Dropout."""
    reg = regularizers.l2(weight_decay)
    for _ in range(2):
        x = layers.Conv2D(
            filters,
            (3, 3),
            padding="same",
            use_bias=False,
            kernel_regularizer=reg,
        )(x)
        x = layers.BatchNormalization(momentum=0.80)(x)
        x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)
    if dropout_rate > 0:
        x = layers.Dropout(dropout_rate)(x)
    return x


def build_custom_cnn(
    input_shape: Tuple[int, int, int] = (IMG_SIZE, IMG_SIZE, NUM_CHANNELS),
    num_classes: int = 13,
) -> tf.keras.Model:
    """Build a 3-block Convolutional Neural Network for road-sign classification."""
    inputs = layers.Input(shape=input_shape, name="sign_image")
    x = inputs

    for filters, drop in ((32, 0.20), (64, 0.25), (128, 0.30)):
        x = _add_conv_block(x, filters=filters, dropout_rate=drop)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(
        128,
        use_bias=False,
        kernel_regularizer=regularizers.l2(1e-4),
    )(x)
    x = layers.BatchNormalization(momentum=0.80)(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.45)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="class_probabilities")(x)

    return models.Model(inputs=inputs, outputs=outputs, name="TrafficSignCNN")


def build_mobilenet_classifier(
    input_shape: Tuple[int, int, int] = (IMG_SIZE, IMG_SIZE, NUM_CHANNELS),
    num_classes: int = 13,
) -> tf.keras.Model:
    """Build a MobileNetV2 transfer-learning classifier (for higher-resolution crops)."""
    inputs = layers.Input(shape=input_shape, name="sign_image")
    # MobileNetV2 expects pixel values in [-1, 1]; our pipeline supplies [0, 1].
    x = layers.Rescaling(scale=2.0, offset=-1.0)(inputs)
    backbone = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
    )
    backbone.trainable = False
    x = backbone(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.35)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="class_probabilities")(x)
    return models.Model(inputs=inputs, outputs=outputs, name="TrafficSignMobileNetV2")


def build_model(
    arch: str = "custom_cnn",
    input_shape: Tuple[int, int, int] = (IMG_SIZE, IMG_SIZE, NUM_CHANNELS),
    num_classes: int = 13,
    learning_rate: float = LEARNING_RATE,
) -> tf.keras.Model:
    """Instantiate and compile the selected TensorFlow classification model."""
    builders = {
        "custom_cnn": build_custom_cnn,
        "mobilenetv2": build_mobilenet_classifier,
    }
    if arch not in builders:
        raise ValueError(f"Unsupported architecture '{arch}'. Choose from {list(builders)}")

    model = builders[arch](input_shape=input_shape, num_classes=num_classes)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
