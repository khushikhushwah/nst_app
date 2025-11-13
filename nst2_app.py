import streamlit as st
import tensorflow as tf
import tensorflow_hub as hub
import numpy as np
from PIL import Image

# ------------------- Page Configuration -------------------
st.set_page_config(page_title="NST 2 App", page_icon="🎨")
st.title("🎨 NST 2 App - Neural Style Transfer using Deep Learning")
st.write("Upload a **content image** and a **style image**, and this app will blend them together using a deep learning model from TensorFlow Hub.")

# ------------------- Load Pretrained Model -------------------
@st.cache_resource
def load_model():
    return hub.load("https://tfhub.dev/google/magenta/arbitrary-image-stylization-v1-256/2")

model = load_model()

# ------------------- Helper Function -------------------
def load_image(uploaded_file):
    img = Image.open(uploaded_file).convert("RGB")
    img = img.resize((512, 512))
    img = np.array(img) / 255.0
    img = tf.convert_to_tensor(img, dtype=tf.float32)
    return img[tf.newaxis, :]

# ------------------- File Upload -------------------
content_file = st.file_uploader("Upload Content Image", type=["jpg", "jpeg", "png"])
style_file = st.file_uploader("Upload Style Image", type=["jpg", "jpeg", "png"])

if content_file and style_file:
    content_image = load_image(content_file)
    style_image = load_image(style_file)

    # Display both uploaded images
    st.image(
        [content_image[0].numpy(), style_image[0].numpy()],
        caption=["Content Image", "Style Image"],
        width=250
    )

    # Style strength slider (alpha)
    alpha = st.slider("🎚️ Adjust Style Intensity", 0.0, 1.0, 1.0, 0.1)

    if st.button("Stylize Image ✨"):
        with st.spinner("Applying style transfer... Please wait ⏳"):
            stylized = model(tf.constant(content_image), tf.constant(style_image))[0]
            # Blend with original based on alpha value
            final = content_image * (1 - alpha) + stylized * alpha
            st.image(final[0].numpy(), caption="Stylized Output", use_column_width=True)
            st.success("✅ Style transfer complete!")
else:
    st.info("Please upload both content and style images to start.")
