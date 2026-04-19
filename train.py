import os
import argparse
import json
import tensorflow as tf

from data_preprocessing import (
    load_metadata, split_data, build_dataset, compute_class_weights
)
from model import build_mobilenet_model, enable_fine_tuning

BATCH_SIZE = 8

def train(args):
    print("📂 Loading dataset...")

    df = load_metadata(args.csv, args.img_dir)
    train_df, val_df, test_df = split_data(df)

    train_ds = build_dataset(train_df, True, BATCH_SIZE)
    val_ds   = build_dataset(val_df, False, BATCH_SIZE)

    class_weights = compute_class_weights(train_df)

    print("🧠 Building model...")
    model, base_model = build_mobilenet_model()

    # ✅ PHASE 1
    print("\n🚀 PHASE 1")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss=tf.keras.losses.CategoricalCrossentropy(from_logits=False),
        metrics=["accuracy"]
    )

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=5,
        class_weight=class_weights
    )

    # ✅ PHASE 2 (fine-tuning)
    print("\n🔥 PHASE 2")

    model = enable_fine_tuning(model, base_model, 100, 1e-5)

    model.compile(   # ❗ IMPORTANT (recompile after fine-tuning)
        optimizer=tf.keras.optimizers.Adam(1e-5),
        loss=tf.keras.losses.CategoricalCrossentropy(from_logits=False),
        metrics=["accuracy"]
    )

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=5,
        class_weight=class_weights
    )

    # 💾 SAVE MODEL
    os.makedirs(args.output, exist_ok=True)

    model.save(os.path.join(args.output, "skin_classifier_final.keras"))

    meta = {
        "image_size": [224, 224],
        "num_classes": 4,
        "class_names": [
            "Melanoma",
            "Eczema-like Nevi",
            "Psoriasis-like Keratosis",
            "Acne / AK"
        ]
    }

    with open(os.path.join(args.output, "model_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("\n✅ TRAINING COMPLETED SUCCESSFULLY!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--csv", required=True)
    parser.add_argument("--img_dir", nargs="+", required=True)
    parser.add_argument("--output", required=True)

    args = parser.parse_args()

    train(args)