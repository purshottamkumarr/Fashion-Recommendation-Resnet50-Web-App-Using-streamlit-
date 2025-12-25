import os
import numpy as np
from tqdm import tqdm
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import Model

# ===============================
# IMAGE DIRECTORY (FIXED)
# ===============================
image_dir = r"E:\Fashion Recommendation Using Resnet 50\images"

# Check directory exists
if not os.path.exists(image_dir):
    raise FileNotFoundError(f"Image directory not found: {image_dir}")

# ===============================
# LOAD RESNET50 MODEL
# ===============================
base_model = ResNet50(
    weights="imagenet",
    include_top=False,
    pooling="avg",
    input_shape=(224, 224, 3)
)
model = Model(inputs=base_model.input, outputs=base_model.output)

# ===============================
# FEATURE EXTRACTION FUNCTION
# ===============================
def extract_features(img_path):
    try:
        img = image.load_img(img_path, target_size=(224, 224))
        img = image.img_to_array(img)
        img = np.expand_dims(img, axis=0)
        img = preprocess_input(img)
        features = model.predict(img, verbose=0)
        return features.flatten()
    except Exception as e:
        print(f"Error processing {img_path}: {e}")
        return None

# ===============================
# EXTRACT FEATURES
# ===============================
image_files = os.listdir(image_dir)

features = []
paths = []

print("🔍 Extracting features...")

for img_name in tqdm(image_files):
    img_path = os.path.join(image_dir, img_name)

    feat = extract_features(img_path)
    if feat is not None:
        features.append(feat)
        paths.append(img_path)

features = np.array(features)

# ===============================
# SAVE FEATURES
# ===============================
np.save("features.npy", features)
np.save("paths.npy", paths)

print("✅ Feature extraction completed")
print("Features shape:", features.shape)
