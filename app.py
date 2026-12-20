"""Streamlit app: Hand Gesture Recognition (MediaPipe landmarks + SVM)."""
import os

import cv2
# Windows: MediaPipe must be imported BEFORE scikit-learn (loaded with the model),
# otherwise its DLL can fail to initialise ("DLL load failed ... _framework_bindings").
import mediapipe  # noqa: F401
import numpy as np
import pandas as pd
import streamlit as st

from model.predict import (GESTURE_EMOJI, GestureSmoother, HandDetector,
                           load_model, predict_image)

st.set_page_config(page_title="Hand Gesture Recognition", page_icon="✋", layout="wide")


@st.cache_resource
def get_detector():
    return HandDetector(static_image_mode=True)


def show_result(result, annotated_bgr, threshold):
    left, right = st.columns([3, 2])
    left.image(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
    with right:
        if result is None:
            st.warning("No hand detected. Try better lighting and keep your whole hand in the frame.")
            return
        label, conf = result["label"], result["confidence"]
        if conf < threshold:
            st.info(f"Not sure — best guess is **{label}** ({conf:.0%}), below your {threshold:.0%} threshold.")
        else:
            st.markdown(f"## {GESTURE_EMOJI.get(label, '')} {label.replace('_', ' ').title()}")
            st.metric("Confidence", f"{conf:.1%}")
        probs = pd.Series(result["probabilities"]).sort_values(ascending=False)
        st.bar_chart(probs)


def classify_bytes(data: bytes, threshold):
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        st.error("Could not read that image.")
        return
    annotated, result = predict_image(img, get_detector())
    show_result(result, annotated, threshold)


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("✋ Gesture Recognition")
    st.caption("MediaPipe finds 21 hand landmarks → geometric features → SVM classifier.")
    threshold = st.slider("Confidence threshold", 0.0, 1.0, 0.6, 0.05)
    try:
        bundle = load_model()
        st.success(f"Model loaded · {len(bundle['classes'])} gestures")
        st.caption(f"Trained on: {bundle.get('data_source', 'n/a')}  \n"
                   f"Test accuracy: {bundle.get('test_accuracy', float('nan')):.1%}")
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()

st.title("Hand Gesture Recognition")
st.write("Show a gesture to the camera or upload a photo. Supported gestures: "
         + "  ".join(f"{e} {g.replace('_', ' ')}" for g, e in GESTURE_EMOJI.items()))

tab_live, tab_photo, tab_upload, tab_rtc, tab_about = st.tabs(
    ["🎥 Live webcam", "📸 Take a photo", "🖼️ Upload", "🌐 Live (WebRTC)", "ℹ️ About"])

# ---------------------------------------------------------------- live (WebRTC, for deployed apps)
with tab_rtc:
    st.caption("Browser-based streaming. Needed when the app is deployed online; on your own PC use the 🎥 Live webcam tab.")
    try:
        import av
        from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, webrtc_streamer

        class GestureProcessor(VideoProcessorBase):
            def __init__(self):
                self.detector = HandDetector(static_image_mode=False)
                self.smoother = GestureSmoother(window=7)
                self.threshold = 0.6

            def recv(self, frame):
                img = cv2.flip(frame.to_ndarray(format="bgr24"), 1)  # mirror, like a selfie view
                annotated, result = predict_image(img, self.detector)
                if result is None:
                    self.smoother.reset()
                    text = "No hand"
                else:
                    label = self.smoother.update(result["label"] if result["confidence"] >= self.threshold else "unsure")
                    text = f"{label.replace('_', ' ')} ({result['confidence']:.0%})"
                cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 40), (0, 0, 0), -1)
                cv2.putText(annotated, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                return av.VideoFrame.from_ndarray(annotated, format="bgr24")

        ctx = webrtc_streamer(
            key="gesture-live",
            video_processor_factory=GestureProcessor,
            rtc_configuration=RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}),
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )
        if ctx.video_processor:
            ctx.video_processor.threshold = threshold
        st.caption("Labels are smoothed over the last few frames so they don't flicker.")
    except Exception as e:  # show the real reason instead of hiding it
        st.error(f"WebRTC mode is unavailable: {type(e).__name__}: {e}")

# ---------------------------------------------------------------- single photo
with tab_photo:
    shot = st.camera_input("Take a picture of your hand")
    if shot:
        classify_bytes(shot.getvalue(), threshold)

# ---------------------------------------------------------------- upload
with tab_upload:
    up = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])
    if up:
        classify_bytes(up.getvalue(), threshold)

# ---------------------------------------------------------------- about
with tab_about:
    st.markdown("""
**How it works**
1. **MediaPipe Hands** locates 21 landmarks on the hand.
2. Landmarks are centred on the wrist and scaled by hand size, then turned into 91 features (joint angles, fingertip distances, pinch distance, orientation).
3. An **RBF-SVM** predicts the gesture; its class probabilities are the confidence scores you see.

**Tips for better results:** good front lighting, one hand, palm roughly facing the camera, hand fully visible.

**Limitations:** static gestures only; accuracy depends on the data the model was trained on
(see the sidebar). Retrain with your own recordings via `scripts/collect_data.py`.
""")


# ---------------------------------------------------------------- live webcam (local OpenCV, no WebRTC)
with tab_live:
    st.caption("Uses your computer's camera directly through OpenCV. Run the app locally to use this tab.")
    c1, c2 = st.columns([1, 3])
    cam_index = c1.number_input("Camera index", min_value=0, max_value=5, value=0, step=1)
    run = c2.toggle("▶️ Start camera", key="local_cam")
    frame_box = st.empty()
    status_box = st.empty()

    if run:
        cap = cv2.VideoCapture(int(cam_index), cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(int(cam_index))
        if not cap.isOpened():
            st.error("Could not open the camera. Close other apps using it (Zoom, Teams...) or try another camera index.")
        else:
            detector = HandDetector(static_image_mode=False)
            smoother = GestureSmoother(window=7)
            try:
                while st.session_state.get("local_cam"):
                    ok, frame = cap.read()
                    if not ok:
                        status_box.warning("Camera returned no frame.")
                        break
                    frame = cv2.flip(frame, 1)  # mirror view
                    annotated, result = predict_image(frame, detector)
                    if result is None:
                        smoother.reset()
                        status_box.info("No hand detected")
                    else:
                        label = smoother.update(result["label"] if result["confidence"] >= threshold else "unsure")
                        emoji = GESTURE_EMOJI.get(label, "🤔")
                        status_box.markdown(f"### {emoji} {label.replace('_', ' ').title()}  ·  {result['confidence']:.0%}")
                    frame_box.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
            finally:
                cap.release()
                detector.close()
