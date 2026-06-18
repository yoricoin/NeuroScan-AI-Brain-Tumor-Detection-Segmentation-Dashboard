import os
import json
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import backend as K

# --- GPU MEMORY CONFIGURATION: 6 GB VRAM LIMIT ---
# GPU:0 = NVIDIA RTX 4060 Laptop (13707 MB)
# GPU:1 = Intel Iris Xe (6950 MB)  <-- do NOT use
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        rtx = gpus[0]  # RTX 4060 is always adapter 0
        tf.config.set_visible_devices(rtx, 'GPU')
        tf.config.set_logical_device_configuration(
            rtx,
            [tf.config.LogicalDeviceConfiguration(memory_limit=6144)]
        )
        print(">> GPU: NVIDIA RTX 4060 Laptop | VRAM limit: 6144 MB (6 GB)")
    except RuntimeError as e:
        print(e)

# --- U-NET++ ARCHITECTURE DEFINITION ---
def conv_block(input_tensor, num_filters):
    """Double convolution block for nodes"""
    x = tf.keras.layers.Conv2D(num_filters, 3, padding='same', kernel_initializer='he_normal')(input_tensor)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation('relu')(x)
    
    x = tf.keras.layers.Conv2D(num_filters, 3, padding='same', kernel_initializer='he_normal')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation('relu')(x)
    return x

def build_unet_plus_plus(input_shape=(128, 128, 3)):
    """Nested U-Net (U-Net++) implementation"""
    inputs = tf.keras.layers.Input(input_shape)
    
    # ------------------ ENCODER / contract pathways ------------------
    # Level 0 (no downsampling)
    x_0_0 = conv_block(inputs, 32)
    
    # Level 1
    x_1_0 = tf.keras.layers.MaxPooling2D(2)(x_0_0)
    x_1_0 = conv_block(x_1_0, 64)
    
    # Level 2
    x_2_0 = tf.keras.layers.MaxPooling2D(2)(x_1_0)
    x_2_0 = conv_block(x_2_0, 128)
    
    # Level 3
    x_3_0 = tf.keras.layers.MaxPooling2D(2)(x_2_0)
    x_3_0 = conv_block(x_3_0, 256)
    
    # Level 4 (bottleneck)
    x_4_0 = tf.keras.layers.MaxPooling2D(2)(x_3_0)
    x_4_0 = conv_block(x_4_0, 512)

    # ------------------ INTERMEDIATE DECODER / dense skip pathways ------------------
    
    # Column j = 1
    x_0_1 = tf.keras.layers.UpSampling2D(2)(x_1_0)
    x_0_1 = tf.keras.layers.concatenate([x_0_0, x_0_1])
    x_0_1 = conv_block(x_0_1, 32)
    
    x_1_1 = tf.keras.layers.UpSampling2D(2)(x_2_0)
    x_1_1 = tf.keras.layers.concatenate([x_1_0, x_1_1])
    x_1_1 = conv_block(x_1_1, 64)
    
    x_2_1 = tf.keras.layers.UpSampling2D(2)(x_3_0)
    x_2_1 = tf.keras.layers.concatenate([x_2_0, x_2_1])
    x_2_1 = conv_block(x_2_1, 128)
    
    x_3_1 = tf.keras.layers.UpSampling2D(2)(x_4_0)
    x_3_1 = tf.keras.layers.concatenate([x_3_0, x_3_1])
    x_3_1 = conv_block(x_3_1, 256)

    # Column j = 2
    x_0_2 = tf.keras.layers.UpSampling2D(2)(x_1_1)
    x_0_2 = tf.keras.layers.concatenate([x_0_0, x_0_1, x_0_2])
    x_0_2 = conv_block(x_0_2, 32)
    
    x_1_2 = tf.keras.layers.UpSampling2D(2)(x_2_1)
    x_1_2 = tf.keras.layers.concatenate([x_1_0, x_1_1, x_1_2])
    x_1_2 = conv_block(x_1_2, 64)
    
    x_2_2 = tf.keras.layers.UpSampling2D(2)(x_3_1)
    x_2_2 = tf.keras.layers.concatenate([x_2_0, x_2_1, x_2_2])
    x_2_2 = conv_block(x_2_2, 128)

    # Column j = 3
    x_0_3 = tf.keras.layers.UpSampling2D(2)(x_1_2)
    x_0_3 = tf.keras.layers.concatenate([x_0_0, x_0_1, x_0_2, x_0_3])
    x_0_3 = conv_block(x_0_3, 32)
    
    x_1_3 = tf.keras.layers.UpSampling2D(2)(x_2_2)
    x_1_3 = tf.keras.layers.concatenate([x_1_0, x_1_1, x_1_2, x_1_3])
    x_1_3 = conv_block(x_1_3, 64)

    # Column j = 4 (final fusion)
    x_0_4 = tf.keras.layers.UpSampling2D(2)(x_1_3)
    x_0_4 = tf.keras.layers.concatenate([x_0_0, x_0_1, x_0_2, x_0_3, x_0_4])
    x_0_4 = conv_block(x_0_4, 32)

    # Output prediction layer (Sigmoid activation for binary segmentation)
    outputs = tf.keras.layers.Conv2D(1, 1, activation='sigmoid')(x_0_4)

    model = tf.keras.models.Model(inputs=inputs, outputs=outputs, name="UNet_Plus_Plus")
    return model

# --- EVALUATION METRICS ---
def dice_coef(y_true, y_pred, smooth=1e-5):
    """Dice coefficient metric calculation"""
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)

def dice_loss(y_true, y_pred):
    """Dice coefficient loss"""
    return 1.0 - dice_coef(y_true, y_pred)

def iou_coef(y_true, y_pred, smooth=1e-5):
    """Intersection over Union (Jaccard Index) metric"""
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    total = K.sum(y_true_f) + K.sum(y_pred_f)
    union = total - intersection
    return (intersection + smooth) / (union + smooth)

# --- COCO DATASET PARSER ---
def load_coco_dataset(dataset_dir, target_size=(128, 128)):
    """Reads Roboflow COCO dataset split and constructs images & labels matrices"""
    images_dir = dataset_dir
    annotations_file = os.path.join(dataset_dir, "_annotations.coco.json")
    
    if not os.path.exists(annotations_file):
        raise FileNotFoundError(f"Annotations file not found: {annotations_file}")

    with open(annotations_file, "r") as f:
        coco_data = json.load(f)

    # Map image IDs to filename metadata
    images_metadata = {img["id"]: img for img in coco_data["images"]}
    
    # Map image IDs to their corresponding segmentation annotations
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

        # Load original image (BGR) and convert to RGB
        img = cv2.imread(img_path)
        if img is None:
            continue
        h_orig, w_orig = img.shape[:2]

        # Draw binary mask from COCO polygons
        mask = np.zeros((h_orig, w_orig), dtype=np.uint8)
        if img_id in annotations_by_image:
            for ann in annotations_by_image[img_id]:
                # segmentation could be polygons or RLE; standard Roboflow is polygon coordinate lists
                if "segmentation" in ann:
                    for seg in ann["segmentation"]:
                        if len(seg) >= 6:  # Needs at least 3 points
                            poly = np.array(seg).reshape((-1, 2)).astype(np.int32)
                            cv2.fillPoly(mask, [poly], 1)

        # Resize both image and mask to (128, 128)
        img_resized = cv2.resize(img, target_size)
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        
        mask_resized = cv2.resize(mask, target_size, interpolation=cv2.INTER_NEAREST)
        mask_expanded = np.expand_dims(mask_resized, axis=-1)  # shape (128, 128, 1)

        # Append normalized image and mask
        X_data.append(img_rgb.astype(np.float32) / 255.0)
        y_data.append(mask_expanded.astype(np.float32))

    return np.array(X_data), np.array(y_data)

# --- TRAINING EXECUTION SCRIPT ---
if __name__ == "__main__":
    # Define folder paths based on Roboflow workspace layout
    base_dataset_path = "brain tumor.v1i.coco (3)/brain tumor.v1i.coco"
    
    train_dir = os.path.join(base_dataset_path, "train")
    valid_dir = os.path.join(base_dataset_path, "valid")
    
    print("=========================================")
    print("[*] NEUROSCAN PRO: TRAINING U-NET++ MODEL")
    print("=========================================")

    # 1. Load splits
    try:
        X_train, y_train = load_coco_dataset(train_dir)
        print(f"Loaded Training Set: {X_train.shape[0]} images.")
        
        X_val, y_val = load_coco_dataset(valid_dir)
        print(f"Loaded Validation Set: {X_val.shape[0]} images.")
    except Exception as e:
        print(f"Failed to load dataset splits: {e}")
        exit(1)

    # 2. Build or Load U-Net++ model
    model_path = "model_unet_plus.h5"
    if os.path.exists(model_path):
        print(f"\nFound existing model weights at '{model_path}'. Loading model to resume training...")
        try:
            model = tf.keras.models.load_model(
                model_path, 
                custom_objects={
                    "dice_coef": dice_coef, 
                    "dice_loss": dice_loss, 
                    "iou_coef": iou_coef
                }
            )
            print("Model loaded successfully. Resuming training...")
        except Exception as e:
            print(f"Error loading existing model: {e}. Building a new one from scratch...")
            model = build_unet_plus_plus(input_shape=(128, 128, 3))
            model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
                loss='binary_crossentropy',
                metrics=[dice_coef, iou_coef, 'accuracy']
            )
    else:
        print("\nNo existing model found. Building U-Net++ Network Architecture from scratch...")
        model = build_unet_plus_plus(input_shape=(128, 128, 3))
        # Compile model with standard binary crossentropy combined with Dice loss monitor
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
            loss='binary_crossentropy',
            metrics=[dice_coef, iou_coef, 'accuracy']
        )
        print("Model compilation complete.")

    # 3. Model callbacks (Checkpoints and early stops)
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            "model_unet_plus.h5", 
            monitor="val_dice_coef", 
            mode="max", 
            save_best_only=True, 
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", 
            patience=10, 
            restore_best_weights=True, 
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", 
            factor=0.5, 
            patience=4, 
            verbose=1
        )
    ]

    # 4. Fit network
    epochs = 50
    batch_size = 16
    print(f"\nStarting training process for {epochs} Epochs (Batch size: {batch_size})...")
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1
    )

    print("\n=========================================")
    print("[DONE] TRAINING COMPLETE!")
    print("Best U-Net++ model saved as 'model_unet_plus.h5'.")
    print("=========================================")

