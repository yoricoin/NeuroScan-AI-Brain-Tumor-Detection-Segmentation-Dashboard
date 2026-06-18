import os
import json
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import backend as K

# --- GPU MEMORY CONFIGURATION: 6 GB VRAM LIMIT ---
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        rtx = gpus[0]
        tf.config.set_visible_devices(rtx, 'GPU')
        tf.config.set_logical_device_configuration(
            rtx,
            [tf.config.LogicalDeviceConfiguration(memory_limit=4096)]  # Use 4GB limit for quick training
        )
        print(">> GPU: NVIDIA RTX 4060 Laptop | VRAM limit: 4096 MB")
    except RuntimeError as e:
        print(e)

# --- STANDARD U-NET ARCHITECTURE ---
def build_simple_unet(input_shape=(128, 128, 3)):
    inputs = tf.keras.layers.Input(input_shape)
    
    # Encoder / Downscaling
    c1 = tf.keras.layers.Conv2D(16, (3, 3), activation='relu', padding='same', kernel_initializer='he_normal')(inputs)
    c1 = tf.keras.layers.BatchNormalization()(c1)
    c1 = tf.keras.layers.Conv2D(16, (3, 3), activation='relu', padding='same', kernel_initializer='he_normal')(c1)
    c1 = tf.keras.layers.BatchNormalization()(c1)
    p1 = tf.keras.layers.MaxPooling2D((2, 2))(c1)
    
    c2 = tf.keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same', kernel_initializer='he_normal')(p1)
    c2 = tf.keras.layers.BatchNormalization()(c2)
    c2 = tf.keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same', kernel_initializer='he_normal')(c2)
    c2 = tf.keras.layers.BatchNormalization()(c2)
    p2 = tf.keras.layers.MaxPooling2D((2, 2))(c2)
    
    c3 = tf.keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same', kernel_initializer='he_normal')(p2)
    c3 = tf.keras.layers.BatchNormalization()(c3)
    c3 = tf.keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same', kernel_initializer='he_normal')(c3)
    c3 = tf.keras.layers.BatchNormalization()(c3)
    p3 = tf.keras.layers.MaxPooling2D((2, 2))(c3)
    
    # Bottleneck
    c4 = tf.keras.layers.Conv2D(128, (3, 3), activation='relu', padding='same', kernel_initializer='he_normal')(p3)
    c4 = tf.keras.layers.BatchNormalization()(c4)
    c4 = tf.keras.layers.Conv2D(128, (3, 3), activation='relu', padding='same', kernel_initializer='he_normal')(c4)
    c4 = tf.keras.layers.BatchNormalization()(c4)
    
    # Decoder / Upscaling
    u5 = tf.keras.layers.UpSampling2D((2, 2))(c4)
    u5 = tf.keras.layers.concatenate([u5, c3])
    c5 = tf.keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same', kernel_initializer='he_normal')(u5)
    c5 = tf.keras.layers.BatchNormalization()(c5)
    c5 = tf.keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same', kernel_initializer='he_normal')(c5)
    c5 = tf.keras.layers.BatchNormalization()(c5)
    
    u6 = tf.keras.layers.UpSampling2D((2, 2))(c5)
    u6 = tf.keras.layers.concatenate([u6, c2])
    c6 = tf.keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same', kernel_initializer='he_normal')(u6)
    c6 = tf.keras.layers.BatchNormalization()(c6)
    c6 = tf.keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same', kernel_initializer='he_normal')(c6)
    c6 = tf.keras.layers.BatchNormalization()(c6)
    
    u7 = tf.keras.layers.UpSampling2D((2, 2))(c6)
    u7 = tf.keras.layers.concatenate([u7, c1])
    c7 = tf.keras.layers.Conv2D(16, (3, 3), activation='relu', padding='same', kernel_initializer='he_normal')(u7)
    c7 = tf.keras.layers.BatchNormalization()(c7)
    c7 = tf.keras.layers.Conv2D(16, (3, 3), activation='relu', padding='same', kernel_initializer='he_normal')(c7)
    c7 = tf.keras.layers.BatchNormalization()(c7)
    
    outputs = tf.keras.layers.Conv2D(1, (1, 1), activation='sigmoid')(c7)
    
    model = tf.keras.models.Model(inputs=[inputs], outputs=[outputs], name="Standard_UNet")
    return model

# --- EVALUATION METRICS ---
def dice_coef(y_true, y_pred, smooth=1e-5):
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)

def dice_loss(y_true, y_pred):
    return 1.0 - dice_coef(y_true, y_pred)

def iou_coef(y_true, y_pred, smooth=1e-5):
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    total = K.sum(y_true_f) + K.sum(y_pred_f)
    union = total - intersection
    return (intersection + smooth) / (union + smooth)

# --- COCO DATASET PARSER ---
def load_coco_dataset(dataset_dir, target_size=(128, 128)):
    images_dir = dataset_dir
    annotations_file = os.path.join(dataset_dir, "_annotations.coco.json")
    
    if not os.path.exists(annotations_file):
        raise FileNotFoundError(f"Annotations file not found: {annotations_file}")

    with open(annotations_file, "r") as f:
        coco_data = json.load(f)

    images_metadata = {img["id"]: img for img in coco_data["images"]}
    
    annotations_by_image = {}
    for ann in coco_data["annotations"]:
        img_id = ann["image_id"]
        if img_id not in annotations_by_image:
            annotations_by_image[img_id] = []
        annotations_by_image[img_id].append(ann)

    X_data = []
    y_data = []

    print(f"Parsing annotations from {annotations_file}...")
    for img_id, img_info in images_metadata.items():
        img_path = os.path.join(images_dir, img_info["file_name"])
        if not os.path.exists(img_path):
            continue

        img = cv2.imread(img_path)
        if img is None:
            continue
        h_orig, w_orig = img.shape[:2]

        mask = np.zeros((h_orig, w_orig), dtype=np.uint8)
        if img_id in annotations_by_image:
            for ann in annotations_by_image[img_id]:
                if "segmentation" in ann:
                    for seg in ann["segmentation"]:
                        if len(seg) >= 6:
                            poly = np.array(seg).reshape((-1, 2)).astype(np.int32)
                            cv2.fillPoly(mask, [poly], 1)

        img_resized = cv2.resize(img, target_size)
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        
        mask_resized = cv2.resize(mask, target_size, interpolation=cv2.INTER_NEAREST)
        mask_expanded = np.expand_dims(mask_resized, axis=-1)

        X_data.append(img_rgb.astype(np.float32) / 255.0)
        y_data.append(mask_expanded.astype(np.float32))

    return np.array(X_data), np.array(y_data)

if __name__ == "__main__":
    base_dataset_path = "brain tumor.v1i.coco (3)/brain tumor.v1i.coco"
    train_dir = os.path.join(base_dataset_path, "train")
    valid_dir = os.path.join(base_dataset_path, "valid")
    
    print("=========================================")
    print("[*] NEUROSCAN PRO: TRAINING STANDARD U-NET")
    print("=========================================")

    # 1. Load splits
    X_train, y_train = load_coco_dataset(train_dir)
    print(f"Loaded Training Set: {X_train.shape[0]} images.")
    
    X_val, y_val = load_coco_dataset(valid_dir)
    print(f"Loaded Validation Set: {X_val.shape[0]} images.")

    # 2. Build model
    model = build_simple_unet(input_shape=(128, 128, 3))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss='binary_crossentropy',
        metrics=[dice_coef, iou_coef, 'accuracy']
    )
    print("Model compiled.")

    # 3. Train (3 epochs is enough for a functional demonstration weights)
    print("Starting training process (3 Epochs)...")
    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=3,
        batch_size=32,
        verbose=1
    )

    # 4. Save to model.h5
    model.save("model.h5")
    print("\n=========================================")
    print("[DONE] Simple U-Net saved as 'model.h5'")
    print("=========================================")
