"""
model.py
────────
CNN model factory: Transfer Learning with MobileNetV2 backbone + custom head.
Supports EfficientNetB0 as an alternative backbone for higher accuracy.
"""

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.applications import MobileNetV2, EfficientNetB0


# ──────────────────────────────────────────────
# CONSTANTS
# ──────────────────────────────────────────────
IMAGE_SIZE  = (224, 224, 3)
NUM_CLASSES = 4
DROPOUT     = 0.4
L2_REG      = 1e-4


# ──────────────────────────────────────────────
# OPTION A: MobileNetV2 (lightweight, fast)
# ──────────────────────────────────────────────
def build_mobilenet_model(num_classes: int = NUM_CLASSES,
                          fine_tune_at: int = 100) -> tf.keras.Model:
    """
    MobileNetV2 backbone with a custom classification head.

    Architecture:
        Input (224×224×3)
            ↓
        MobileNetV2 (ImageNet weights, frozen initially)
            ↓
        GlobalAveragePooling2D          → (1280,)
            ↓
        BatchNormalization
            ↓
        Dense(512, ReLU, L2)           → (512,)
            ↓
        Dropout(0.4)
            ↓
        Dense(256, ReLU, L2)           → (256,)
            ↓
        Dropout(0.3)
            ↓
        Dense(num_classes, Softmax)    → (4,)

    Args:
        num_classes : Number of output classes
        fine_tune_at: Layer index from which to unfreeze for fine-tuning
                      (set to 0 to fine-tune the entire backbone)

    Returns:
        Compiled Keras model (phase-1 ready — backbone frozen)
    """
    # ── Backbone ──────────────────────────────
    base = MobileNetV2(
        input_shape=IMAGE_SIZE,
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False   # Phase 1: freeze all backbone layers

    # ── Custom Classification Head ────────────
    inputs = tf.keras.Input(shape=IMAGE_SIZE)
    x = base(inputs, training=False)         # training=False → BN in inference mode
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)

    x = layers.Dense(
        512, activation="relu",
        kernel_regularizer=regularizers.l2(L2_REG)
    )(x)
    x = layers.Dropout(DROPOUT)(x)

    x = layers.Dense(
        256, activation="relu",
        kernel_regularizer=regularizers.l2(L2_REG)
    )(x)
    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="SkinDiseaseClassifier_MobileNetV2")

    # ── Phase-1 Compilation (head only) ───────
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )
    return model, base


# ──────────────────────────────────────────────
# OPTION B: EfficientNetB0 (higher accuracy)
# ──────────────────────────────────────────────
def build_efficientnet_model(num_classes: int = NUM_CLASSES) -> tf.keras.Model:
    """
    EfficientNetB0 backbone with identical classification head.
    Achieves ~2-4% higher accuracy vs MobileNetV2 at cost of inference speed.
    """
    base = EfficientNetB0(
        input_shape=IMAGE_SIZE,
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False

    inputs = tf.keras.Input(shape=IMAGE_SIZE)

    # EfficientNet includes its own rescaling; no manual /255 needed
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)

    x = layers.Dense(512, activation="relu",
                     kernel_regularizer=regularizers.l2(L2_REG))(x)
    x = layers.Dropout(DROPOUT)(x)
    x = layers.Dense(256, activation="relu",
                     kernel_regularizer=regularizers.l2(L2_REG))(x)
    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="SkinDiseaseClassifier_EfficientNetB0")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy",
                 tf.keras.metrics.Precision(name="precision"),
                 tf.keras.metrics.Recall(name="recall")],
    )
    return model, base


# ──────────────────────────────────────────────
# FINE-TUNING HELPER
# ──────────────────────────────────────────────
def enable_fine_tuning(model: tf.keras.Model,
                       base_model: tf.keras.Model,
                       fine_tune_at: int = 100,
                       lr: float = 1e-5) -> tf.keras.Model:
    """
    Phase 2: Unfreeze top layers of the backbone for fine-tuning.

    Call this AFTER phase-1 training converges (typically 10-15 epochs).
    Using a very low LR (1e-5) prevents catastrophic forgetting.

    Args:
        model       : Full Keras model
        base_model  : The backbone sub-model
        fine_tune_at: Unfreeze all layers from this index onwards
        lr          : Learning rate for fine-tuning (keep very small)

    Returns:
        Recompiled model ready for fine-tuning
    """
    base_model.trainable = True

    # Freeze layers before fine_tune_at
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False

    trainable = sum(1 for l in base_model.layers if l.trainable)
    print(f"Fine-tuning: {trainable} layers unfrozen (from layer {fine_tune_at})")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy",
                 tf.keras.metrics.Precision(name="precision"),
                 tf.keras.metrics.Recall(name="recall")],
    )
    return model


# ──────────────────────────────────────────────
# OPTION C: CUSTOM CNN (no pretrained weights)
# ──────────────────────────────────────────────
def build_custom_cnn(num_classes: int = NUM_CLASSES) -> tf.keras.Model:
    """
    Lightweight custom CNN for educational purposes / low-resource environments.
    Less accurate than transfer learning variants but fully transparent.

    Architecture:
        Conv(32) → Pool → Conv(64) → Pool → Conv(128) → Pool
        → Flatten → Dense(256) → Dropout → Dense(num_classes)
    """
    model = models.Sequential([
        layers.Input(shape=IMAGE_SIZE),

        # Block 1
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),

        # Block 2
        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),

        # Block 3
        layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),

        # Block 4
        layers.Conv2D(256, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.GlobalAveragePooling2D(),

        # Classifier
        layers.Dense(256, activation="relu",
                     kernel_regularizer=regularizers.l2(L2_REG)),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax"),
    ], name="SkinDiseaseClassifier_CustomCNN")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy",
                 tf.keras.metrics.Precision(name="precision"),
                 tf.keras.metrics.Recall(name="recall")],
    )
    return model


# ──────────────────────────────────────────────
# QUICK TEST
# ──────────────────────────────────────────────
if __name__ == "__main__":
    model, base = build_mobilenet_model()
    model.summary()
    print(f"\nTotal params: {model.count_params():,}")
    print(f"Trainable params: {sum(tf.size(w).numpy() for w in model.trainable_weights):,}")
