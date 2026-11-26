import streamlit as st
import os
import sys
import tempfile
import shutil
from PIL import Image

# Ensure root import path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.detector import load_model, predict_face
from utils.face_extractor import extract_primary_face
from utils.media_extractor import IMAGE_EXTS, VIDEO_EXTS, extract_media_from_url
from utils.video_processor import process_video

st.set_page_config(
    page_title="Deepfake Detection System",
    page_icon="🔍",
    layout="centered"
)

# Custom CSS to hide Streamlit input instructions ("Press Enter to apply")
st.markdown("""
<style>
    [data-testid="stWidgetInstructions"],
    [data-testid="stInputInstructions"],
    div[data-testid="stInputInstructions"],
    span[data-testid="stWidgetInstructions"],
    small,
    .st-emotion-cache-1wivap2 {
        display: none !important;
        visibility: hidden !important;
        opacity: 0 !important;
        height: 0px !important;
    }
</style>
""", unsafe_allow_html=True)

st.title("🔍 Deepfake Detection System")
st.write("Upload an Image/Video file or enter any Social Media link (YouTube, Instagram, Facebook, TikTok, Twitter/X) to analyze for deepfakes.")


# Load cached model
@st.cache_resource
def get_model():
    model, device = load_model()
    return model, device


with st.spinner("Loading Neural Network..."):
    model, device = get_model()


def render_image_analysis(image: Image.Image):
    """Runs deepfake detection on a PIL image and displays results."""
    with st.spinner("Analyzing image for deepfake forgery artifacts..."):
        face_crop, box, has_face = extract_primary_face(image, fallback_to_full=True)
        pred = predict_face(model, face_crop, device)

        is_fake = pred['is_deepfake']
        confidence = pred['confidence'] * 100

        st.divider()
        if is_fake:
            st.error(f"🚨 **Prediction: DEEPFAKE** (Confidence: {confidence:.2f}%)")
        else:
            st.success(f"✅ **Prediction: REAL** (Confidence: {confidence:.2f}%)")

        col1, col2 = st.columns(2)
        col1.metric("Real Probability", f"{pred['probs']['real']*100:.2f}%")
        col2.metric("Deepfake Probability", f"{pred['probs']['deepfake']*100:.2f}%")


def render_video_analysis(video_path: str, max_frames: int, decode_error_msg: str):
    """Runs deepfake detection on a video file and displays results."""
    progress_bar = st.progress(0, text="Analyzing video frames... (0%)")

    def update_progress(current, total):
        if total > 0:
            pct = min(1.0, current / total)
            progress_bar.progress(pct, text=f"Analyzing video frames... ({int(pct*100)}%)")

    results = process_video(
        video_path=video_path,
        model=model,
        device=device,
        sample_rate=15,
        max_frames=max_frames,
        progress_callback=update_progress
    )

    progress_bar.progress(1.0, text="Analysis Complete! (100%)")

    if results.get('error'):
        st.warning(decode_error_msg)
    else:
        is_fake = results['is_deepfake']
        confidence = results['confidence'] * 100

        st.divider()
        if is_fake:
            st.error(f"🚨 **Overall Video Prediction: DEEPFAKE** (Confidence: {confidence:.2f}%)")
        else:
            st.success(f"✅ **Overall Video Prediction: REAL** (Confidence: {confidence:.2f}%)")

        col1, col2, col3 = st.columns(3)
        col1.metric("Avg Fake Probability", f"{results['avg_fake_prob']*100:.2f}%")
        col2.metric("Max Fake Probability", f"{results['max_fake_prob']*100:.2f}%")
        col3.metric("Fake Frame Ratio", f"{results['fake_frame_ratio']*100:.1f}%")


# Input Options (Tabs for File Upload vs URL Input)
tab1, tab2 = st.tabs(["📁 Upload File", "🌐 Any Social Media / Web Link"])

# TAB 1: File Upload
with tab1:
    uploaded_file = st.file_uploader(
        "Choose an Image or Video file",
        type=["jpg", "jpeg", "png", "webp", "mp4", "avi", "mov", "webm"]
    )

    if uploaded_file is not None:
        file_name = uploaded_file.name.lower()
        ext = os.path.splitext(file_name)[1]

        if ext in IMAGE_EXTS:
            image = Image.open(uploaded_file).convert('RGB')
            st.image(image, caption="Uploaded Image", use_container_width=True)

            if st.button("Analyze Uploaded Image", type="primary", use_container_width=True, key="btn_upload_img"):
                render_image_analysis(image)

        elif ext in VIDEO_EXTS:
            st.video(uploaded_file)
            max_frames_sel = st.slider("Select Keyframes to Analyze:", min_value=10, max_value=200, value=30, step=10, key="upload_slider")

            if st.button("Analyze Uploaded Video", type="primary", use_container_width=True, key="btn_upload_vid"):
                video_path = None
                try:
                    tfile = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
                    tfile.write(uploaded_file.read())
                    tfile.close()
                    video_path = tfile.name
                    render_video_analysis(
                        video_path,
                        max_frames=max_frames_sel,
                        decode_error_msg="⚠️ Unable to decode video file stream. Please ensure the file is a valid video in standard MP4 format."
                    )
                finally:
                    if video_path and os.path.exists(video_path):
                        try:
                            os.remove(video_path)
                        except Exception:
                            pass

# TAB 2: Social Media & Any Web URL Detection
with tab2:
    url_input = st.text_input(
        "Enter Link (YouTube, Instagram, Facebook, Twitter, TikTok, or Direct Image/Video URL):",
        placeholder="Enter URL..."
    )
    submit_url = st.button("Analyze Link Media", type="primary", use_container_width=True, key="btn_url_submit")

    url_output_container = st.container()

    if submit_url:
        clean_url = url_input.strip()
        with url_output_container:
            if not clean_url:
                st.error("Please paste an Image or Video URL first.")
            else:
                media_res = None
                try:
                    with st.spinner("Extracting media stream from platform link..."):
                        media_res = extract_media_from_url(clean_url)

                    if media_res['success'] and media_res['media_type'] == 'image' and media_res['image'] is not None:
                        st.image(media_res['image'], caption="Extracted Image", use_container_width=True)
                        render_image_analysis(media_res['image'])

                    elif media_res['success'] and media_res['media_type'] == 'video' and media_res['video_path'] and os.path.exists(media_res['video_path']):
                        st.video(media_res['video_path'])
                        render_video_analysis(
                            media_res['video_path'],
                            max_frames=30,
                            decode_error_msg="⚠️ Unable to decode video stream from URL. Please try downloading the video file directly and uploading it."
                        )

                    else:
                        st.error("Unable to extract media from link. Please verify that the link is public or try copying the direct image/video URL.")
                        if media_res.get('error_detail'):
                            st.info(f"Details: {media_res['error_detail']}")
                finally:
                    if media_res and media_res.get('temp_dir') and os.path.exists(media_res['temp_dir']):
                        shutil.rmtree(media_res['temp_dir'], ignore_errors=True)
