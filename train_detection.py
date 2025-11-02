# #corrected code
# import os
# import matplotlib.pyplot as plt
# import cv2

# base_dir = r"C:\Users\hp\Downloads\ml_projects\pneumonia_detection\chest_xray"

# print("✅ Does base folder exist?", os.path.exists(base_dir))
# print("📂 Contents of base folder:", os.listdir(base_dir))

# for folder in ['train', 'test', 'val']:
#     normal = len(os.listdir(os.path.join(base_dir, folder, 'NORMAL')))
#     pneu = len(os.listdir(os.path.join(base_dir, folder, 'PNEUMONIA')))
#     print(f"{folder.upper()} - NORMAL: {normal}, PNEUMONIA: {pneu}")

# # --- FIX STARTS HERE ---
# def get_valid_image_path(folder_path):
#     for file in os.listdir(folder_path):
#         if file.lower().endswith(('.jpg', '.jpeg', '.png')):
#             return os.path.join(folder_path, file)
#     return None

# img_path_normal = get_valid_image_path(os.path.join(base_dir, 'train', 'NORMAL'))
# img_path_pneu = get_valid_image_path(os.path.join(base_dir, 'train', 'PNEUMONIA'))

# print("Normal image path:", img_path_normal)
# print("Pneumonia image path:", img_path_pneu)

# img_normal = cv2.imread(img_path_normal)
# img_pneu = cv2.imread(img_path_pneu)

# print("Normal image loaded:", img_normal is not None)
# print("Pneumonia image loaded:", img_pneu is not None)

# # OPTIONAL: show the two images side by side
# if img_normal is not None and img_pneu is not None:
#     plt.figure(figsize=(8, 4))
#     plt.subplot(1, 2, 1)
#     plt.imshow(cv2.cvtColor(img_normal, cv2.COLOR_BGR2RGB))
#     plt.title('Normal')
#     plt.axis('off')

#     plt.subplot(1, 2, 2)
#     plt.imshow(cv2.cvtColor(img_pneu, cv2.COLOR_BGR2RGB))
#     plt.title('Pneumonia')
#     plt.axis('off')

#     plt.show()

#  #convert BGR to RGB
# #when you load an image using cv2, it loads in BGR format by default..so we convert it to RGB
# img_normal=cv2.cvtColor(img_normal, cv2.COLOR_BGR2RGB)
# img_pneu=cv2.cvtColor(img_pneu, cv2.COLOR_BGR2RGB)
# #plot the images to visualize the dataset
# plt.figure(figsize=(8,4))
# plt.subplot(1,2,1)
# plt.imshow(img_normal)
# plt.title("Normal")
# plt.axis('off')

# plt.subplot(1,2,2)
# plt.imshow(img_pneu)
# plt.title("Pneumonia")
# plt.axis('off')
# plt.show()



import os
import matplotlib.pyplot as plt
import cv2
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Flatten, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# ===============================
# ✅ STEP 1: Dataset Paths
# ===============================
base_dir = r"C:\Users\hp\Downloads\ml_projects\pneumonia_detection\chest_xray"
train_dir = os.path.join(base_dir, 'train')
test_dir = os.path.join(base_dir, 'test')
val_dir = os.path.join(base_dir, 'val')

# ===============================
# ✅ STEP 2: Image Data Generators
# ===============================
# Image augmentation for training data to reduce overfitting...computer does not understand images directly so we augment images to create variations
train_datagen = ImageDataGenerator(
    rescale=1./255,          # normalize pixel values
    rotation_range=15,        # random rotation
    shear_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True
)

val_test_datagen = ImageDataGenerator(rescale=1./255)

# Flow images from directory
train_gen = train_datagen.flow_from_directory(
    train_dir,
    target_size=(150, 150),
    batch_size=32,
    class_mode='binary'
)

val_gen = val_test_datagen.flow_from_directory(
    val_dir,
    target_size=(150, 150),
    batch_size=32,
    class_mode='binary'
)

test_gen = val_test_datagen.flow_from_directory(
    test_dir,
    target_size=(150, 150),
    batch_size=32,
    class_mode='binary',
    shuffle=False
)

# ===============================
# ✅ STEP 3: CNN Model Building
# ===============================
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(150, 150, 3)),
    MaxPooling2D(2, 2),

    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')  # Binary classification
])

# ===============================
# ✅ STEP 4: Compile Model
# ===============================
model.compile(optimizer=Adam(learning_rate=0.0001),
              loss='binary_crossentropy',
              metrics=['accuracy'])

model.summary()

# ===============================
# ✅ STEP 5: Callbacks
# ===============================
early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
checkpoint = ModelCheckpoint('best_pneumonia_model.keras', save_best_only=True)

# ===============================
# ✅ STEP 6: Train Model
# ===============================
history = model.fit(
    train_gen,
    epochs=10,
    validation_data=val_gen,
    callbacks=[early_stop, checkpoint]
)

# ===============================
# ✅ STEP 7: Plot Accuracy & Loss
# ===============================
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.legend()
plt.title('Accuracy')

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.legend()
plt.title('Loss')
plt.show()

# ===============================
# ✅ STEP 8: Evaluate on Test Data
# ===============================
test_loss, test_acc = model.evaluate(test_gen)
print(f"🧪 Test Accuracy: {test_acc:.4f}")
print(f"🧪 Test Loss: {test_loss:.4f}")

# ===============================
# ✅ STEP 9: Confusion Matrix
# ===============================
y_true = test_gen.classes
y_pred = (model.predict(test_gen) > 0.5).astype("int32")

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=['Normal', 'Pneumonia'], yticklabels=['Normal', 'Pneumonia'])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# ===============================
# ✅ STEP 10: Classification Report
# ===============================
print(classification_report(y_true, y_pred, target_names=['Normal', 'Pneumonia']))

# ===============================
# ✅ STEP 11: Predict on New Image
# ===============================
def predict_image(img_path):
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (150, 150))
    img = np.expand_dims(img, axis=0) / 255.0

    pred = model.predict(img)[0][0]
    label = "Pneumonia" if pred > 0.5 else "Normal"

    plt.imshow(cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB))
    plt.title(f"Prediction: {label}")
    plt.axis('off')
    plt.show()

    print(f"Prediction: {label}, Confidence: {pred:.4f}")

# Example usage:
# predict_image(img_path_pneu)
# predict_image(img_path_normal)
