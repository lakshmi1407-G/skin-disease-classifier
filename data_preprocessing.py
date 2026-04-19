import os
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

IMG_SIZE = (224, 224)

# ✅ Load metadata
def load_metadata(csv_path, img_dirs):
    df = pd.read_csv(csv_path)

    label_map = {
        'mel': 'Melanoma',
        'nv': 'Eczema-like Nevi',
        'bkl': 'Psoriasis-like Keratosis',
        'akiec': 'Acne / AK'
    }

    df = df[df['dx'].isin(label_map.keys())]
    df['label'] = df['dx'].map(label_map)

    image_paths = []
    for img_id in df['image_id']:
        for folder in img_dirs:
            path = os.path.join(folder, img_id + ".jpg")
            if os.path.exists(path):
                image_paths.append(path)
                break

    df['path'] = image_paths
    df = df.dropna()

    return df


# ✅ Split data
def split_data(df):
    train_df, temp_df = train_test_split(df, test_size=0.3, stratify=df['label'], random_state=42)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df['label'], random_state=42)
    return train_df, val_df, test_df


# ✅ Preprocess image
def preprocess_image(path, label):
    image = tf.io.read_file(path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, IMG_SIZE)
    image = image / 255.0
    return image, label


# ✅ Encode label
def encode_label(label):
    classes = ["Melanoma", "Eczema-like Nevi", "Psoriasis-like Keratosis", "Acne / AK"]
    label = tf.argmax(tf.cast(tf.equal(label, classes), tf.int32))
    return tf.one_hot(label, depth=4)


# ✅ Dataset builder (FINAL FIXED)
def build_dataset(df, training=True, batch_size=8):
    paths = df['path'].values
    labels = df['label'].values

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    if training:
        ds = ds.shuffle(1000)

    ds = ds.map(lambda x, y: (preprocess_image(x, y)[0], encode_label(y)),
                num_parallel_calls=tf.data.AUTOTUNE)

    ds = ds.batch(batch_size)
    ds = ds.prefetch(tf.data.AUTOTUNE)

    return ds


# ✅ FIXED CLASS WEIGHTS (ERROR FREE)
def compute_class_weights(df):
    from sklearn.utils.class_weight import compute_class_weight

    classes = np.array(["Melanoma", "Eczema-like Nevi",
                        "Psoriasis-like Keratosis", "Acne / AK"])

    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=classes,
        y=df['label'].values
    )

    return dict(enumerate(class_weights))