import streamlit as st
import cv2
from PIL import Image
import numpy as np
from ultralytics import YOLO

# -----------------------------------------------------------
# Load YOLOv8 Trained Model
# -----------------------------------------------------------
@st.cache_resource
def load_model():
    return YOLO("best.pt")

model = load_model()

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

# Confidence threshold slider
confidence_threshold = st.sidebar.slider(
    "Detection Confidence Threshold", min_value=0.1, max_value=1.0, value=0.5, step=0.05
)

# Show model classes
st.sidebar.subheader("🔹 Model Classes")
classes = model.names
class_list = ', '.join([str(c) for c in classes.values()])
st.sidebar.info(f"Your model can detect the following classes:\n\n{class_list}")

# -----------------------------------------------------------
# Helper Function: Run Detection
# -----------------------------------------------------------
def detect_objects(image_np):
    """
    image_np: RGB NumPy array
    returns: RGB NumPy array with annotations
    """
    results = model.predict(source=image_np, conf=confidence_threshold)
    annotated_frame = results[0].plot(line_width=2)
    return annotated_frame  # Already RGB

# -----------------------------------------------------------
# IMAGE UPLOAD MODE
# -----------------------------------------------------------
if mode == "Image Upload":
    st.subheader("📸 Upload an Image for Detection")
    uploaded_file = st.file_uploader("Choose an image", type=["jpg", "png", "jpeg"])

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")  # Ensure RGB
        image_np = np.array(image)  # Convert to NumPy array
        st.image(image_np, caption="Uploaded Image", use_container_width=True)

        if st.button("Run Object Detection"):
            with st.spinner("Detecting objects..."):
                result_img = detect_objects(image_np)
            st.image(result_img, caption="Detected Objects", use_container_width=True)

# -----------------------------------------------------------
# REAL-TIME WEBCAM MODE
# -----------------------------------------------------------
elif mode == "Live Webcam":
    st.subheader("🎥 Real-Time Object Detection with Webcam")
    start_button = st.button("Start Webcam")
    stop_button = st.button("Stop Webcam")

    frame_window = st.empty()
    cap = None

    if start_button:
        cap = cv2.VideoCapture(0)
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                st.write("Failed to grab frame")
                break

            # Convert BGR (OpenCV) to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Run YOLO detection
            annotated_frame = detect_objects(frame_rgb)

            # Display
            frame_window.image(annotated_frame, channels="RGB", use_container_width=True)

            # Stop webcam
            if stop_button:
                cap.release()
                break

        if cap is not None:
            cap.release()

# -----------------------------------------------------------
# Footer
# -----------------------------------------------------------
st.markdown("""
<hr>
<p style="text-align:center; font-size:14px; color:gray;">
    Developed with ❤️ using Streamlit + YOLOv8
</p>
""", unsafe_allow_html=True)
