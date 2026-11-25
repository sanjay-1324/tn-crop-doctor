import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.applications import MobileNetV2, ResNet50
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support

# Paths and Parameters
TRAIN_DIR = 'dataset/train'
VAL_DIR = 'dataset/val'
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10  # Increase to 20-25 when you add your full dataset

os.makedirs('models', exist_ok=True)
os.makedirs('evaluation_results', exist_ok=True)

# 1. Data Augmentation & Generators
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=25,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

val_generator = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

NUM_CLASSES = train_generator.num_classes
CLASS_NAMES = list(train_generator.class_indices.keys())

# Save class indices for Flask app
with open('models/class_indices.json', 'w') as f:
    json.dump(CLASS_NAMES, f)

# 2. Define the 3 Models
def build_custom_cnn():
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
        MaxPooling2D(2, 2),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(NUM_CLASSES, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def build_mobilenetv2():
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    base_model.trainable = False
    x = GlobalAveragePooling2D()(base_model.output)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.3)(x)
    output = Dense(NUM_CLASSES, activation='softmax')(x)
    model = Model(inputs=base_model.input, outputs=output)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def build_resnet50():
    base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    base_model.trainable = False
    x = GlobalAveragePooling2D()(base_model.output)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.3)(x)
    output = Dense(NUM_CLASSES, activation='softmax')(x)
    model = Model(inputs=base_model.input, outputs=output)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

models_dict = {
    "Custom_CNN": build_custom_cnn(),
    "MobileNetV2": build_mobilenetv2(),
    "ResNet50": build_resnet50()
}

results = {}
y_true = val_generator.classes

# 3. Train and Evaluate Each Model
for name, model in models_dict.items():
    print(f"\n================ Training {name} ================")
    history = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=EPOCHS
    )
    
    # Predict on validation set
    val_generator.reset()
    preds = model.predict(val_generator)
    y_pred = np.argmax(preds, axis=1)
    
    # Calculate metrics
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
    results[name] = {"Accuracy": acc, "Precision": prec, "Recall": rec, "F1-Score": f1}
    
    print(f"\n--- {name} Classification Report ---")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, zero_division=0))
    
    # Save MobileNetV2 as primary deployment model
    if name == "MobileNetV2":
        model.save('models/mobilenetv2_crop_doctor.h5')
        
        # Plot Confusion Matrix for MobileNetV2
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
        plt.title('MobileNetV2 Confusion Matrix')
        plt.ylabel('Actual Class')
        plt.xlabel('Predicted Class')
        plt.tight_layout()
        plt.savefig('evaluation_results/confusion_matrix.png')
        plt.close()

# 4. Plot Model Comparison Graph
model_names = list(results.keys())
accuracies = [results[m]["Accuracy"] * 100 for m in model_names]
f1_scores = [results[m]["F1-Score"] * 100 for m in model_names]

x = np.arange(len(model_names))
width = 0.35

fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(x - width/2, accuracies, width, label='Accuracy (%)', color='#2e7d32')
ax.bar(x + width/2, f1_scores, width, label='F1-Score (%)', color='#81c784')

ax.set_ylabel('Percentage (%)')
ax.set_title('Model Comparison: Custom CNN vs MobileNetV2 vs ResNet50')
ax.set_xticks(x)
ax.set_xticklabels(model_names)
ax.set_ylim(0, 105)
ax.legend()

plt.tight_layout()
plt.savefig('evaluation_results/model_comparison.png')
plt.close()

print("\nTraining complete! Results saved in 'evaluation_results/' and model saved in 'models/'.")