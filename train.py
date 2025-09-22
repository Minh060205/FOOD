import os
import numpy as np
from keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from keras.models import Sequential
from keras.layers import Dense, Dropout
from keras.optimizers import Adam
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
from keras import regularizers
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
import joblib

# ------------- CONFIG --------------
DATA_DIR = r"C:\Users\ADMIN\Downloads\vn_food_regconition\vn_food_dataset"  # <-- sửa đường dẫn dataset
IMG_SIZE = (150, 150)
COLOR_MODE = 'grayscale'
BATCH = 32
EPOCHS = 60

CLASS_NAMES = ['com_tam', 'pho', 'banh_mi', 'banh_cuon', 'banh_xeo']

# Augmentation (offline)
AUGMENT_FACTOR = 3

# PCA components
N_COMPONENTS = 300   # giảm xuống 100

# Output files
OUT_MODEL = "vn_food.h5"   # vẫn lưu HDF5
OUT_PCA = "pca.pkl"
OUT_CLASSES = "classes.txt"

# ---------------- Load images (grayscale) ----------------
print("Loading images...")
X_imgs, y = [], []
classes = CLASS_NAMES

for label, cls in enumerate(classes):
    cls_dir = os.path.join(DATA_DIR, cls)
    if not os.path.isdir(cls_dir):
        raise FileNotFoundError(f"Folder not found: {cls_dir}")
    for fname in os.listdir(cls_dir):
        path = os.path.join(cls_dir, fname)
        try:
            img = load_img(path, target_size=IMG_SIZE, color_mode='grayscale')
            arr = img_to_array(img).astype('float32') / 255.0
            X_imgs.append(arr)
            y.append(label)
        except Exception as e:
            print("Skipping file:", path, "err:", e)

X_imgs = np.array(X_imgs)
y = np.array(y)
n_orig = len(X_imgs)
print("Loaded:", X_imgs.shape, "labels:", np.bincount(y))

# ---------------- Augmentation offline ----------------
if AUGMENT_FACTOR > 1:
    print(f"Applying offline augmentation (factor={AUGMENT_FACTOR}) ...")
    datagen = ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.05,
        zoom_range=0.15,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    target_total = n_orig * AUGMENT_FACTOR
    to_generate = target_total - n_orig

    gen = datagen.flow(X_imgs, y, batch_size=32, shuffle=True)
    X_aug, y_aug, generated = [], [], 0

    while generated < to_generate:
        bx, by = next(gen)
        for i in range(len(bx)):
            X_aug.append(bx[i])
            y_aug.append(int(by[i]))
            generated += 1
            if generated >= to_generate:
                break

    X_aug = np.array(X_aug)
    y_aug = np.array(y_aug)

    X_all = np.concatenate([X_imgs, X_aug], axis=0)
    y_all = np.concatenate([y, y_aug], axis=0)
    print("After augmentation:", X_all.shape)
else:
    X_all, y_all = X_imgs.copy(), y.copy()

# ---------------- Flatten for PCA ----------------
n_samples = len(X_all)
H, W = IMG_SIZE
X_flat = X_all.reshape(n_samples, H*W)

max_components = min(n_samples - 1, H*W)
if N_COMPONENTS > max_components:
    N_COMPONENTS = max_components
    print("Adjusted N_COMPONENTS to", N_COMPONENTS)

# ---------------- PCA ----------------
print(f"Fitting PCA (components={N_COMPONENTS}) ...")
pca = PCA(n_components=N_COMPONENTS, random_state=42)
X_pca = pca.fit_transform(X_flat)
print("PCA done. Shape:", X_pca.shape)

# ---------------- Train/Val split ----------------
X_train, X_val, y_train, y_val = train_test_split(
    X_pca, y_all, test_size=0.2, random_state=42, stratify=y_all
)

# ---------------- ANN with L2 ----------------
def create_ann(input_dim, num_classes):
    model = Sequential([
        Dense(256, activation='relu',
              kernel_regularizer=regularizers.l2(1e-4),
              input_shape=(input_dim,)),
        Dropout(0.4),

        Dense(64, activation='relu',
              kernel_regularizer=regularizers.l2(1e-4)),
        Dropout(0.4),

        Dense(num_classes, activation='softmax')
    ])
    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

model = create_ann(N_COMPONENTS, len(classes))
model.summary()

# callbacks
es = EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)
rlp = ReduceLROnPlateau(monitor='val_loss', patience=5, factor=0.5, min_lr=1e-6, verbose=1)

# ---------------- Train ----------------
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH,
    callbacks=[es, rlp],
    verbose=1
)

# ---------------- Save model + PCA + classes ----------------
print("Saving model and PCA...")
model.save(OUT_MODEL)   # vẫn lưu HDF5
joblib.dump(pca, OUT_PCA)
with open(OUT_CLASSES, "w", encoding="utf-8") as f:
    for c in classes:
        f.write(c + "\n")

print("Saved:", OUT_MODEL, OUT_PCA, OUT_CLASSES)
