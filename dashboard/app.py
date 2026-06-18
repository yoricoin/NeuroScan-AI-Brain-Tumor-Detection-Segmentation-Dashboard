import os
import io
import base64
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras import backend as K
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

# Configure GPU memory growth to prevent VRAM saturation
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(">> GPU memory growth enabled successfully!")
    except RuntimeError as e:
        print(f"RuntimeError while setting GPU memory growth: {e}")

# Initialize FastAPI App
app = FastAPI(
    title="NeuroScan Pro - Brain Tumor Detection API",
    description="Backend API serving U-Net and U-Net++ segmentation models for clinical MRI analysis.",
    version="1.0.0"
)

# Enable CORS for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Custom Metrics/Losses for Loading Keras Models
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

# Cache for loaded models
models_cache = {}

def get_model(model_name: str):
    """Loads and caches the requested model to keep inference fast."""
    if model_name not in models_cache:
        # We search in multiple paths to handle different workspace directory resolutions
        paths_to_try = [
            f"{model_name}.h5",
            f"../{model_name}.h5",
            os.path.join(os.path.dirname(__file__), f"../{model_name}.h5"),
            os.path.join(os.path.dirname(__file__), f"{model_name}.h5")
        ]
        model_path = None
        for p in paths_to_try:
            if os.path.exists(p):
                model_path = p
                break
                
        if not model_path:
            raise HTTPException(
                status_code=404, 
                detail=f"Model file '{model_name}.h5' not found. Please ensure it is compiled and present in the project folder."
            )
        
        print(f">> Loading model from path: {model_path}...")
        try:
            models_cache[model_name] = tf.keras.models.load_model(
                model_path,
                compile=False
            )
            print(f">> Loaded model '{model_name}' successfully!")
        except Exception as e:
            print(f"Error loading model: {e}")
            raise HTTPException(status_code=500, detail=f"Failed to load model weights: {str(e)}")
            
    return models_cache[model_name]

@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    model_type: str = Form("simple_unet")
):
    """
    Accepts an MRI scan image, processes it, runs it through the selected model,
    and returns the predicted mask + tumor clinical parameters.
    """
    # 1. Read bytes & decode
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError("Invalid image file or format.")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to process image: {str(e)}")

    h_orig, w_orig = img_bgr.shape[:2]

    # 2. Preprocessing
    # Convert BGR to RGB (models trained on RGB)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    # Resize to (128, 128)
    img_resized = cv2.resize(img_rgb, (128, 128))
    # Normalize to [0, 1] float32
    img_normalized = img_resized.astype(np.float32) / 255.0
    # Add batch dimension
    input_tensor = np.expand_dims(img_normalized, axis=0)

    # 3. Model selection & prediction
    model_file_key = "model" if model_type == "simple_unet" else "model_unet_plus"
    try:
        model = get_model(model_file_key)
        # Run inference
        prediction = model.predict(input_tensor)[0]  # shape (128, 128, 1)
    except HTTPException as he:
        raise he
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference execution failed: {str(e)}")

    # 4. Upscale probability mask back to original resolution
    mask_resized = cv2.resize(prediction, (w_orig, h_orig), interpolation=cv2.INTER_LINEAR)
    
    # Ensure values stay in bounds [0.0, 1.0]
    mask_resized = np.clip(mask_resized, 0.0, 1.0)

    # 5. Calculate Clinical Metadata (at standard 0.5 threshold)
    threshold = 0.5
    binary_mask = (mask_resized > threshold).astype(np.uint8)
    tumor_pixels = int(np.sum(binary_mask))
    total_pixels = int(binary_mask.size)
    tumor_area_pct = float(tumor_pixels / total_pixels) * 100.0

    # We determine tumor detection if there is a minimum cluster of pixels
    tumor_detected = bool(tumor_pixels > 15)

    avg_confidence = 0.0
    centroid_x = None
    centroid_y = None
    bbox = None

    if tumor_detected:
        avg_confidence = float(np.mean(mask_resized[mask_resized > threshold]))
        
        # Calculate contours to extract bounding boxes and centroids
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            M = cv2.moments(largest_contour)
            if M["m00"] != 0:
                centroid_x = int(M["m10"] / M["m00"])
                centroid_y = int(M["m01"] / M["m00"])
            else:
                centroid_x, centroid_y = None, None
                
            x, y, w, h = cv2.boundingRect(largest_contour)
            bbox = [x, y, x + w, y + h] # [x_min, y_min, x_max, y_max]

    # 6. Encode outputs to base64 strings
    # Original Image
    _, img_encoded = cv2.imencode(".png", img_bgr)
    img_b64 = base64.b64encode(img_encoded).decode("utf-8")

    # Raw grayscale probability mask (0-255)
    mask_uint8 = (mask_resized * 255.0).astype(np.uint8)
    _, mask_encoded = cv2.imencode(".png", mask_uint8)
    mask_b64 = base64.b64encode(mask_encoded).decode("utf-8")

    # 7. Assemble response
    payload = {
        "success": True,
        "model_type": model_type,
        "original_image": f"data:image/png;base64,{img_b64}",
        "probability_mask": f"data:image/png;base64,{mask_b64}",
        "metrics": {
            "tumor_detected": tumor_detected,
            "tumor_area_percentage": round(tumor_area_pct, 3),
            "average_confidence": round(avg_confidence, 4),
            "centroid": {"x": centroid_x, "y": centroid_y} if centroid_x is not None else None,
            "bounding_box": bbox,
            "dimensions": {"width": w_orig, "height": h_orig}
        }
    }
    
    return JSONResponse(content=payload)

# Serve Frontend static directory if it exists
static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(static_dir):
    app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")
else:
    # Setup placeholder fallback to let developer know frontend needs creation
    @app.get("/", response_class=HTMLResponse)
    def index_placeholder():
        return """
        <html>
            <head><title>NeuroScan Pro Dashboard</title></head>
            <body style="font-family: sans-serif; text-align: center; padding: 50px; background: #0f172a; color: #f8fafc;">
                <h1>NeuroScan Pro Backend Live</h1>
                <p>FastAPI server is running. Static frontend assets directory 'static' not populated yet.</p>
            </body>
        </html>
        """

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
