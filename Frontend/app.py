# ===========================================================
# Streamlit App: Multi-Class Object Detection with YOLOv8
# Using Your Trained Model (best.pt)
# ===========================================================

import streamlit as st
import cv2
from PIL import Image
import numpy as np
from import YOLO

# -----------------------------------------------------------
# Load YOLOv8 Trained Model (best.pt)
# -----------------------------------------------------------
@st.cache_resource
def load_model():
    return YOLO("best.pt")  # use your trained model

model = load_model()
confidence_threshold = 0.5  # detection confidence threshold

# -----------------------------------------------------------
# Streamlit Page Config
# -----------------------------------------------------------
st.set_page_config(page_title="Multi-Class Object Detection", layout="wide")

st.markdown("""
    <h2 style="text-align:center; color:#4CAF50;">
        Multi-Class Object Detection System
        <br>Using Your Trained YOLOv8 Model
    </h2>
    <p style="text-align:center; font-size:16px;">
        Upload an image or use the webcam to perform real-time object detection.
    </p>
""", unsafe_allow_html=True)

# -----------------------------------------------------------
# Sidebar Settings
# -----------------------------------------------------------
st.sidebar.title("⚙️ Settings")
mode = st.sidebar.radio("Select Input Mode:", ["Image Upload", "Live Webcam"])

# Optional: Adjust confidence threshold
confidence_threshold = st.sidebar.slider(
    "Detection Confidence Threshold", min_value=0.1, max_value=1.0, value=0.5, step=0.05
)

# Show model classes
st.sidebar.subheader("🔹 Model Classes")
classes = model.names  # Dictionary: {0: 'person', 1: 'bicycle', ...}
class_list = ', '.join([str(c) for c in classes.values()])
st.sidebar.info(f"Your model can detect the following classes:\n\n{class_list}")

# -----------------------------------------------------------
# Helper Function: Run Detection
# -----------------------------------------------------------
def detect_objects(image):
    results = model.predict(source=image, conf=confidence_threshold)
    annotated_frame = results[0].plot(line_width=2)
    return annotated_frame

# -----------------------------------------------------------
# IMAGE UPLOAD MODE
# -----------------------------------------------------------
if mode == "Image Upload":
    st.subheader("📸 Upload an Image for Detection")
    uploaded_file = st.file_uploader("Choose an image", type=["jpg", "png", "jpeg"])

    if uploaded_file:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_container_width=True)

        if st.button("Run Object Detection"):
            with st.spinner("Detecting objects..."):
                result_img = detect_objects(np.array(image))
                # Convert BGR to RGB for Streamlit
                result_img = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)

            st.image(result_img, caption="Detected Objects", use_container_width=True)

# -----------------------------------------------------------
# REAL-TIME WEBCAM MODE
# -----------------------------------------------------------
elif mode == "Live Webcam":
    st.subheader("🎥 Real-Time Object Detection with Webcam")
    
    # Initialize session state for webcam control
    if "webcam_running" not in st.session_state:
        st.session_state.webcam_running = False
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("▶️ Start Webcam", key="start_btn"):
            st.session_state.webcam_running = True
    with col2:
        if st.button("⏹️ Stop Webcam", key="stop_btn"):
            st.session_state.webcam_running = False
    
    frame_window = st.empty()
    
    if st.session_state.webcam_running:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("❌ Unable to access webcam. Please check camera permissions.")
        else:
            try:
                while st.session_state.webcam_running:
                    ret, frame = cap.read()
                    if not ret:
                        st.error("Failed to grab frame from webcam")
                        break
                    
                    # YOLO detection
                    results = model.predict(frame, conf=confidence_threshold)
                    annotated_frame = results[0].plot()
                    annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                    
                    # Display frame
                    frame_window.image(annotated_frame, channels="RGB", use_container_width=True)
            finally:
                cap.release()
                frame_window.empty()

# -----------------------------------------------------------
# Footer
# -----------------------------------------------------------
st.markdown("""
    <hr>
    <p style="text-align:center; font-size:14px; color:gray;">
        Developed with ❤️ using Streamlit + YOLOv8
    </p>
""", unsafe_allow_html=True)
