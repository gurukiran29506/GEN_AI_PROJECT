import tensorflow as tf
import numpy as np
import os
import random

# Load model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "plant_disease_model.h5")
if not os.path.exists(model_path):
    print("Model file not found. Please train the model first.")
    exit(1)

model = tf.keras.models.load_model(model_path)
print("Loaded model successfully.")

# Paths
dataset_path = os.path.join(BASE_DIR, "project", "PlantVillage", "val")
class_names = sorted([name for name in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, name))])

print(f"Model output classes count: {model.output_shape[1]}")
print(f"Validation classes count: {len(class_names)}")

total_tested = 0
total_correct = 0

print("\n--- Testing Model Predictions ---")
print(f"{'Class Name':<45} | {'Tested':<6} | {'Correct':<7} | {'Accuracy':<8}")
print("-" * 75)

for idx, class_name in enumerate(class_names):
    class_dir = os.path.join(dataset_path, class_name)
    all_images = [f for f in os.listdir(class_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    if not all_images:
        continue
        
    # Sample up to 3 random images
    sampled = random.sample(all_images, min(3, len(all_images)))
    class_correct = 0
    class_tested = len(sampled)
    
    for img_name in sampled:
        img_path = os.path.join(class_dir, img_name)
        try:
            img = tf.keras.utils.load_img(img_path, target_size=(128, 128))
            img_arr = tf.keras.utils.img_to_array(img)
            img_arr = np.expand_dims(img_arr, axis=0) / 255.0
            
            preds = model.predict(img_arr, verbose=0)
            pred_idx = np.argmax(preds[0])
            
            if pred_idx == idx:
                class_correct += 1
        except Exception as e:
            print(f"Error testing image {img_name}: {e}")
            
    total_tested += class_tested
    total_correct += class_correct
    accuracy = (class_correct / class_tested) * 100 if class_tested > 0 else 0
    print(f"{class_name:<45} | {class_tested:<6} | {class_correct:<7} | {accuracy:.1f}%")

overall_acc = (total_correct / total_tested) * 100 if total_tested > 0 else 0
print("-" * 75)
print(f"OVERALL ACCURACY: {total_correct}/{total_tested} ({overall_acc:.2f}%)")
