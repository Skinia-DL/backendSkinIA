from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import StreamingResponse
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import os
from typing import Optional

app = FastAPI(title="Image Generation API", version="1.0.0")

# Global variable to store the loaded model
model = None

def load_model(model_path: str):
    """Load the Keras model from the specified path"""
    global model
    try:
        model = tf.keras.models.load_model(model_path)
        print(f"Model loaded successfully from {model_path}")
        return True
    except Exception as e:
        print(f"Error loading model: {e}")
        return False

def preprocess_image(image: Image.Image, target_size=(256, 256)):
    """Preprocess the input image for the model"""
    # Convert to RGB if necessary
    if image.mode != 'RGB':
        image = image.convert('RGB')

    # Resize image
    image = image.resize(target_size)

    # Convert to numpy array and normalize
    img_array = np.array(image)
    img_array = img_array.astype(np.float32) / 255.0

    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)

    return img_array

def postprocess_image(prediction):
    """Convert model prediction back to PIL Image"""
    # Remove batch dimension
    prediction = np.squeeze(prediction, axis=0)

    # Denormalize
    prediction = (prediction * 255).astype(np.uint8)

    # Convert to PIL Image
    return Image.fromarray(prediction)

@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    model_path = "model/densenet_generator_final_200.keras"
    if not load_model(model_path):
        print("Warning: Could not load model on startup")

@app.get("/")
async def root():
    return {"message": "Image Generation API", "status": "running"}

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }

@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    """Generate evolved image from input image"""

    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    # Validate file type
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")

    try:
        # Read and process the uploaded image
        contents = await file.read()
        input_image = Image.open(io.BytesIO(contents))

        # Preprocess for model
        processed_input = preprocess_image(input_image)

        # Make prediction
        prediction = model.predict(processed_input)

        # Postprocess result
        output_image = postprocess_image(prediction)

        # Convert to bytes for response
        img_buffer = io.BytesIO()
        output_image.save(img_buffer, format='PNG')
        img_buffer.seek(0)

        return StreamingResponse(
            io.BytesIO(img_buffer.read()),
            media_type="image/png",
            headers={"Content-Disposition": "attachment; filename=generated_image.png"}
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")

@app.post("/change-model")
async def change_model(model_name: str):
    """Change the active model"""

    valid_models = [
        "densenet_generator_final_200.keras",
        "densenet_generator_final_tl.keras",
        "densenet_generator_final.keras"
    ]

    if model_name not in valid_models:
        raise HTTPException(status_code=400, detail="Invalid model name")

    model_path = f"model/{model_name}"

    if not os.path.exists(model_path):
        raise HTTPException(status_code=404, detail="Model file not found")

    success = load_model(model_path)

    if success:
        return {"message": f"Model changed to {model_name}", "status": "success"}
    else:
        raise HTTPException(status_code=500, detail="Failed to load model")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)