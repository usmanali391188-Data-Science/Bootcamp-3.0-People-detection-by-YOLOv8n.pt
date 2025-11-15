import streamlit as st
import cv2
import tempfile
from yolo_person_tracking.main_processing import process_video

st.title("🎥 YOLOv8 Person Detection + Tracking")

uploaded = st.file_uploader("Upload a video", type=["mp4", "mov", "avi"])

if uploaded:
    st.video(uploaded)

    if st.button("Process Video"):
        with st.spinner("Processing... Please wait"):

            # Save temp uploaded file
            temp_input = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            temp_input.write(uploaded.read())

            output_path = "output/result.mp4"

            # Run YOLO + tracking
            unique_people = process_video(temp_input.name, output_path)

        st.success(f"✅ Done! Unique People Count: {unique_people}")
        st.video(output_path)
