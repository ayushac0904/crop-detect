import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image

# --- CONFIGURATION ---
MODEL_PATH = "crop_model_final_v3.tflite"
LABELS_PATH = "labels.txt"
IMAGE_SIZE = 240  # Must match the training input size

st.set_page_config(page_title="Crop Disease/Type Detector", page_icon="🌾")

# --- CORE FUNCTIONS ---
@st.cache_resource
def load_model_and_labels():
    """Loads the TFLite model and labels. Cached so it only runs once."""
    # Load TFLite model and allocate tensors
    interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()
    
    # Get input and output details
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    # Load labels
    with open(LABELS_PATH, "r") as f:
        labels = [line.strip() for line in f.readlines()]
        
    return interpreter, input_details, output_details, labels

def preprocess_image(image):
    """Resizes and formats the image for the EfficientNetV2B1 model."""
    # Convert to RGB (in case of PNG with alpha channel)
    image = image.convert("RGB")
    
    # Resize to exactly what the model expects
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE))
    
    # Convert to numpy array and add batch dimension: (1, 240, 240, 3)
    input_arr = np.array(image, dtype=np.float32)
    input_arr = np.expand_dims(input_arr, axis=0)
    
    return input_arr

def run_inference(interpreter, input_details, output_details, input_tensor):
    """Feeds the image to the TFLite model and returns the prediction."""
    # Set the input tensor
    interpreter.set_tensor(input_details[0]['index'], input_tensor)
    
    # Run the model
    interpreter.invoke()
    
    # Extract the output probabilities
    output_data = interpreter.get_tensor(output_details[0]['index'])
    return output_data[0]

# --- UI LAYOUT ---
st.title("🌾 Crop Detection AI")
st.write("Upload an image to identify the crop class using our custom TFLite model.")

# Load backend assets
try:
    interpreter, input_details, output_details, class_names = load_model_and_labels()
except Exception as e:
    st.error(f"Failed to load model or labels. Please ensure '{MODEL_PATH}' and '{LABELS_PATH}' are in the same directory. Error: {e}")
    st.stop()

# File Uploader
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display the uploaded image
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Uploaded Image")
        image = Image.open(uploaded_file)
        st.image(image, use_container_width=True)

    with col2:
        st.subheader("Analysis")
        with st.spinner("Analyzing image..."):
            # 1. Preprocess
            input_tensor = preprocess_image(image)
            
            # 2. Predict
            predictions = run_inference(interpreter, input_details, output_details, input_tensor)
            
            # 3. Process results
            top_index = np.argmax(predictions)
            top_class = class_names[top_index]
            top_confidence = predictions[top_index] * 100
            
            st.success(f"**Prediction:** {top_class}")
            st.info(f"**Confidence:** {top_confidence:.2f}%")
            
            st.write("---")
            st.write("**Full Breakdown:**")
            
            # Show a progress bar for all classes to see model's thought process
            for i, (label, prob) in enumerate(zip(class_names, predictions)):
                st.write(f"{label}: {prob*100:.1f}%")
                st.progress(float(prob))
