import cv2
import numpy as np
import streamlit as st
from PIL import Image

# -------------------- Page Configuration --------------------
st.set_page_config(
    page_title="Shape & Contour Analyzer",
    layout="wide"
)

st.title("🔷 Shape & Contour Analyzer")
st.write("Upload an image to detect shapes and analyze contours")

# -------------------- Image Upload --------------------
uploaded_file = st.file_uploader(
    "Upload an Image",
    type=["jpg", "jpeg", "png"]
)

# -------------------- Shape Detection Function --------------------
def detect_shapes(image):
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Reduce noise
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Adaptive thresholding (works on light backgrounds)
    thresh = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11,
        2
    )

    # Invert so shapes become white
    thresh = cv2.bitwise_not(thresh)

    # Morphological cleanup
    kernel = np.ones((3, 3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Find contours
    contours, _ = cv2.findContours(
        thresh,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    output = image.copy()
    results = []

    for cnt in contours:
        area = cv2.contourArea(cnt)

        # Ignore small noise
        if area < 1000:
            continue

        perimeter = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.03 * perimeter, True)

        # Shape classification
        if len(approx) == 3:
            shape = "Triangle"
        elif len(approx) == 4:
            shape = "Rectangle"
        elif len(approx) > 4:
            shape = "Circle"
        else:
            shape = "Unknown"

        # Draw contour and label
        cv2.drawContours(output, [cnt], -1, (0, 255, 0), 3)
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.putText(
            output,
            shape,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 0, 0),
            2
        )

        results.append({
            "Shape": shape,
            "Area": round(area, 2),
            "Perimeter": round(perimeter, 2)
        })

    return output, results

# -------------------- Main App Logic --------------------
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    image_np = np.array(image)

    detected_img, shape_data = detect_shapes(image_np)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(image, use_container_width=True)

    with col2:
        st.subheader("Detected Shapes")
        st.image(detected_img, use_container_width=True)

    st.subheader("Analysis Results")
    st.write("**Total Objects Detected:**", len(shape_data))
    st.table(shape_data)
