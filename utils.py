import cv2
import numpy as np
import os
import joblib

IMG_SIZE = (150, 150)
PCA_PATH = "pca.pkl"
CLASSES_PATH = "classes.txt"

# Load PCA (must exist after running train_pca.py)
if os.path.exists(PCA_PATH):
    pca = joblib.load(PCA_PATH)
else:
    pca = None

# Load class names
if os.path.exists(CLASSES_PATH):
    with open(CLASSES_PATH, "r", encoding="utf-8") as f:
        CLASS_NAMES = [line.strip() for line in f.readlines() if line.strip()]
else:
    CLASS_NAMES = ['com_tam','pho','banh_mi','banh_cuon','banh_xeo']

def preprocess_image_path(path):
    """
    Read image, grayscale, resize to IMG_SIZE, rescale to [0,1],
    flatten and apply PCA.transform (return shape (1, n_components)).
    """
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    img = cv2.resize(img, (IMG_SIZE[1], IMG_SIZE[0]))
    img = img.astype("float32") / 255.0
    flat = img.flatten().reshape(1, -1)   # (1, H*W)
    if pca is None:
        # If PCA not found, just return flat (not recommended)
        return flat
    transformed = pca.transform(flat)     # (1, n_components)
    return transformed
