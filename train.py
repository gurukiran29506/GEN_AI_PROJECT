import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam
import numpy as np
import os
import random

# 1. Dataset paths (configurable, relative by default)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
base_path = os.path.join(BASE_DIR, "project", "PlantVillage")
train_dir = os.path.join(base_path, "train")
val_dir = os.path.join(base_path, "val")

if not os.path.exists(train_dir) or not os.path.exists(val_dir):
    raise FileNotFoundError(f"Please check the dataset paths. Could not find train/val under {base_path}")

# 2. Get class names alphabetically (38 classes)
class_names = sorted([name for name in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, name))])
num_classes = len(class_names)
print(f"Detected {num_classes} classes.")

# 3. Dynamic subset loader to ensure rapid training on CPU
def load_dataset_subset(directory, max_images_per_class=150):
    images_list = []
    labels_list = []
    
    print(f"Loading up to {max_images_per_class} images per class from: {directory}")
    for class_idx, class_name in enumerate(class_names):
        class_path = os.path.join(directory, class_name)
        if not os.path.exists(class_path):
            continue
            
        all_files = [f for f in os.listdir(class_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        # Shuffle files to get a representative random sample
        random.shuffle(all_files)
        
        selected_files = all_files[:max_images_per_class]
        for file_name in selected_files:
            file_path = os.path.join(class_path, file_name)
            try:
                # Load image at 128x128
                img = tf.keras.utils.load_img(file_path, target_size=(128, 128))
                img_arr = tf.keras.utils.img_to_array(img)
                images_list.append(img_arr)
                labels_list.append(class_idx)
            except Exception as e:
                # Skip corrupt images
                continue
                
    X = np.array(images_list, dtype='float32') / 255.0
    y = tf.keras.utils.to_categorical(np.array(labels_list), num_classes=num_classes)
    return X, y

# Load training data (150 images per class)
X_train, y_train = load_dataset_subset(train_dir, max_images_per_class=150)
print(f"Loaded {X_train.shape[0]} training images.")

# Load validation data (30 images per class)
X_val, y_val = load_dataset_subset(val_dir, max_images_per_class=30)
print(f"Loaded {X_val.shape[0]} validation images.")

# Shuffle the training dataset indices
train_indices = np.arange(X_train.shape[0])
np.random.shuffle(train_indices)
X_train = X_train[train_indices]
y_train = y_train[train_indices]

# 4. Lightweight, High-Quality CNN Architecture
model = Sequential([
    Input(shape=(128, 128, 3)),
    
    # First Conv Block
    Conv2D(32, (3, 3), activation='relu', padding='same'),
    MaxPooling2D((2, 2)),
    
    # Second Conv Block
    Conv2D(64, (3, 3), activation='relu', padding='same'),
    MaxPooling2D((2, 2)),
    
    # Third Conv Block
    Conv2D(128, (3, 3), activation='relu', padding='same'),
    MaxPooling2D((2, 2)),
    
    # Flatten & Dense
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.4),
    Dense(num_classes, activation='softmax')
])

# Compile Model
model.compile(
    optimizer=Adam(learning_rate=0.0002),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# 5. Fit the model (5 epochs is extremely fast and gets good features on 5,700 images)
print("Starting training...")
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=6,
    batch_size=32
)

# 6. Save Model
model_path = os.path.join(BASE_DIR, "plant_disease_model.h5")
model.save(model_path)
print(f"Model saved successfully as {model_path}")

# 7. Basic evaluation artifacts (SRS: sklearn/matplotlib)
try:
    from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
    import matplotlib.pyplot as plt

    preds = model.predict(X_val, batch_size=32, verbose=0)
    y_true = np.argmax(y_val, axis=1)
    y_pred = np.argmax(preds, axis=1)
    acc = accuracy_score(y_true, y_pred)
    print(f"Validation accuracy: {acc:.4f}")
    report = classification_report(y_true, y_pred, target_names=class_names, zero_division=0)
    out_dir = os.path.join(BASE_DIR, "evaluation")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "train_classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(f"Validation accuracy: {acc:.4f}\n\n{report}")
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(12, 10))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Validation Confusion Matrix")
    plt.colorbar()
    ticks = np.arange(len(class_names))
    plt.xticks(ticks, class_names, rotation=90, fontsize=5)
    plt.yticks(ticks, class_names, fontsize=5)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "train_confusion_matrix.png"), dpi=180)
    plt.close()
    print(f"Evaluation artifacts saved in {out_dir}")
except Exception as e:
    print(f"Evaluation artifact generation skipped: {e}")