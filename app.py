import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np

# Page Config
st.set_page_config(page_title="Face Mask Detection", page_icon="😷")

st.title("😷 Face Mask Detection")
st.write("Upload an image to check if people are wearing masks.")

# --- Sidebar for Model Selection ---
st.sidebar.header("Model Settings")
model_source = st.sidebar.radio("Select Model Source", ["Use local 'best.pt'", "Upload .pt file"])
model = None

# Logic to load the model
try:
    if model_source == "Use local 'best.pt'":
        try:
            # Make sure this is your MASK detection model
            model = YOLO('best.pt') 
            st.sidebar.success("Loaded 'best.pt' successfully!")
        except Exception:
            st.sidebar.error("Could not find 'best.pt'. Please place it in the folder.")
            
    elif model_source == "Upload .pt file":
        model_file = st.sidebar.file_uploader("Upload your trained .pt file", type=['pt'])
        if model_file is not None:
            with open("temp_mask_model.pt", "wb") as f:
                f.write(model_file.getbuffer())
            model = YOLO("temp_mask_model.pt")
            st.sidebar.success("Model loaded successfully!")
except Exception as e:
    st.error(f"Error loading model: {e}")

# --- Main Image Upload ---
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file is not None and model is not None:
    # 1. Display Original
    image = Image.open(uploaded_file)
    st.image(image, caption="Original Image", use_container_width=True)
    
    # 2. Inference
    if st.button("Check for Masks"):
        with st.spinner('Analyzing faces...'):
            try:
                # Run prediction
                results = model.predict(image, conf=0.25)
                
                # Plot results
                res_plotted = results[0].plot()
                
                # Convert BGR (OpenCV) to RGB (Streamlit)
                res_plotted_rgb = res_plotted[:, :, ::-1]
                
                # Display Image
                st.subheader("Detection Result")
                st.image(res_plotted_rgb, caption="Analyzed Image", use_container_width=True)
                
                # 3. Count Statistics
                boxes = results[0].boxes
                if len(boxes) > 0:
                    class_names = model.names
                    detected_classes = [class_names[int(cls)] for cls in boxes.cls]
                    
                    # Logic to count masks vs no-masks
                    # (Adjust strings 'mask'/'no-mask' to match your dataset labels)
                    mask_count = 0
                    no_mask_count = 0
                    
                    for c in detected_classes:
                        label = c.lower()
                        if 'no' in label or 'incorrect' in label:
                            no_mask_count += 1
                        elif 'mask' in label:
                            mask_count += 1
                            
                    # Display Stats
                    st.write("### 📊 Summary")
                    col1, col2 = st.columns(2)
                    col1.metric("✅ Wearing Mask", mask_count)
                    col2.metric("⚠️ No Mask", no_mask_count, delta_color="inverse")
                    
                    if no_mask_count > 0:
                        st.error(f"Warning: Detected {no_mask_count} person(s) without a mask!")
                    else:
                        st.success("Everyone appears to be wearing a mask.")
                else:
                    st.warning("No faces detected.")
                    
            except Exception as e:
                st.error(f"Error during detection: {e}")

elif uploaded_file is not None and model is None:
    st.warning("Please upload or load your trained model first!")