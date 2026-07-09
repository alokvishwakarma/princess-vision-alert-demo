
import streamlit as st
import cv2
import numpy as np
from PIL import Image
import pandas as pd
from datetime import datetime

st.set_page_config(page_title="Princess Vision Alert Demo", layout="wide")

st.title("Princess Vision Alert Demo")
st.caption("Computer vision + business rules demo for cruise disembarkation tag validation")

st.markdown("""
This prototype simulates a cruise operations workflow:

1. Guest wears/holds a colored disembarkation tag.
2. Camera/image detects the tag color.
3. System checks whether the guest is at the correct **Gangway** or meeting location.
4. Staff gets an alert if the guest appears to be in the wrong place.
""")

# Sample operational rules
rules = pd.DataFrame([
    {"tag_color": "Blue", "scheduled_time": "08:30", "meeting_location": "International Café", "expected_gangway": "Gangway 1"},
    {"tag_color": "Red", "scheduled_time": "09:00", "meeting_location": "Princess Theater", "expected_gangway": "Gangway 2"},
    {"tag_color": "Yellow", "scheduled_time": "09:30", "meeting_location": "Vista Lounge", "expected_gangway": "Gangway 1"},
    {"tag_color": "Green", "scheduled_time": "10:00", "meeting_location": "Crown Grill", "expected_gangway": "Gangway 3"},
    {"tag_color": "Orange", "scheduled_time": "10:30", "meeting_location": "Casino", "expected_gangway": "Gangway 2"},
    {"tag_color": "Purple", "scheduled_time": "11:00", "meeting_location": "Atrium", "expected_gangway": "Gangway 3"},
])

COLOR_RANGES = {
    "Blue":    [((90, 60, 40), (135, 255, 255))],
    "Red":     [((0, 70, 50), (10, 255, 255)), ((170, 70, 50), (180, 255, 255))],
    "Yellow":  [((20, 70, 70), (35, 255, 255))],
    "Green":   [((40, 50, 40), (85, 255, 255))],
    "Orange":  [((10, 80, 80), (20, 255, 255))],
    "Purple":  [((135, 50, 40), (165, 255, 255))],
}

def detect_dominant_tag_color(image: Image.Image):
    """Detect prominent colored tag-like areas using HSV masking."""
    img = np.array(image.convert("RGB"))
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    scores = {}
    masks = {}

    for color_name, ranges in COLOR_RANGES.items():
        combined = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lower, upper in ranges:
            mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
            combined = cv2.bitwise_or(combined, mask)

        # Clean small noise
        kernel = np.ones((5, 5), np.uint8)
        combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)

        pixel_count = int(cv2.countNonZero(combined))
        scores[color_name] = pixel_count
        masks[color_name] = combined

    best_color = max(scores, key=scores.get)
    total_pixels = hsv.shape[0] * hsv.shape[1]
    confidence = scores[best_color] / max(total_pixels, 1)

    # Find bounding box for best color
    bbox = None
    contours, _ = cv2.findContours(masks[best_color], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) > 50:
            x, y, w, h = cv2.boundingRect(largest)
            bbox = (x, y, w, h)

    annotated = img.copy()
    if bbox:
        x, y, w, h = bbox
        cv2.rectangle(annotated, (x, y), (x+w, y+h), (255, 255, 255), 3)
        cv2.putText(annotated, best_color, (x, max(y-10, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2)

    return best_color, confidence, annotated, scores

with st.sidebar:
    st.header("Current Checkpoint")
    current_location_type = st.radio("Checkpoint type", ["Gangway", "Meeting Location"])
    if current_location_type == "Gangway":
        current_location = st.selectbox("Current Gangway", ["Gangway 1", "Gangway 2", "Gangway 3"])
    else:
        current_location = st.selectbox(
            "Current Meeting Location",
            ["International Café", "Princess Theater", "Vista Lounge", "Crown Grill", "Casino", "Atrium"]
        )

    st.divider()
    st.header("Manual Override")
    manual_color = st.selectbox("Use manual tag color if image detection is weak", ["Auto Detect"] + list(COLOR_RANGES.keys()))

tab1, tab2, tab3 = st.tabs(["Demo", "Rules", "Pitch"])

with tab1:
    col1, col2 = st.columns([1, 1])

    with col1:
        uploaded = st.file_uploader("Upload image containing a colored tag", type=["png", "jpg", "jpeg"])
        st.info("Tip: For demo testing, upload a photo with a visible blue/red/yellow/green/orange/purple object or printed tag.")

        if uploaded:
            image = Image.open(uploaded)
            st.image(image, caption="Input image", use_container_width=True)
        else:
            image = None

    with col2:
        st.subheader("Detection Result")

        if image:
            detected_color, confidence, annotated, scores = detect_dominant_tag_color(image)

            if manual_color != "Auto Detect":
                detected_color = manual_color
                confidence = 1.0

            st.image(annotated, caption="Detected tag area", use_container_width=True)

            rule = rules[rules["tag_color"] == detected_color].iloc[0]

            expected_value = rule["expected_gangway"] if current_location_type == "Gangway" else rule["meeting_location"]
            is_correct = (current_location == expected_value)

            st.metric("Detected Tag", detected_color)
            st.metric("Detection Confidence", f"{confidence:.2%}")

            st.write("Expected schedule:")
            st.dataframe(pd.DataFrame([rule]), use_container_width=True, hide_index=True)

            if is_correct:
                st.success(f"✅ Correct: {detected_color} tag is expected at {current_location}.")
            else:
                st.error(f"🚨 Alert: {detected_color} tag is expected at {expected_value}, but guest is at {current_location}.")

                st.markdown("### Staff Action")
                st.write(f"Politely redirect guest to **{expected_value}**.")
                st.write(f"Scheduled time: **{rule['scheduled_time']}**")
                st.write(f"Meeting location: **{rule['meeting_location']}**")
                st.write(f"Expected gangway: **{rule['expected_gangway']}**")

            with st.expander("Debug: color pixel scores"):
                st.json(scores)
        else:
            st.warning("Upload an image to run detection.")

with tab2:
    st.subheader("Sample Disembarkation Rules")
    st.dataframe(rules, use_container_width=True, hide_index=True)

    st.markdown("""
    In a production system, this rules table would come from shipboard operational systems,
    guest manifests, disembarkation schedules, or staff configuration.
    """)

with tab3:
    st.subheader("Prototype Pitch")
    st.markdown("""
    **Problem:** During disembarkation, guests may arrive at the wrong gangway or meeting point.  
    Staff must visually check tags, remember schedules, and redirect guests under time pressure.

    **Solution:** A camera-assisted workflow alert system detects disembarkation tags and checks them against operational rules in real time.

    **Value:**
    - Reduces guest confusion.
    - Helps staff catch mistakes earlier.
    - Improves disembarkation flow.
    - Converts visual inspection into a rule-based operational alert.
    - Can be extended to baggage, crew movement, shore excursion staging, and accessibility workflows.

    **Important:** This demo does not identify guests or use facial recognition. It only detects tag color and applies operational rules.
    """)
