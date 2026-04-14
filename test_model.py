import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import tensorflow as tf

print("🔄 Loading model...")

model = tf.keras.models.load_model(
    "Trained_Model.h5",
    compile=False
)

print("✅ MODEL LOADED SUCCESSFULLY")