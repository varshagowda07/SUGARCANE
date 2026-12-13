import streamlit as st
from PIL import Image
import io

st.set_page_config(page_title="Image Display Test")

st.title("Streamlit Image Display Test")

# Create a simple test image
img = Image.new("RGB", (400, 250), color="green")

# Convert it to PNG bytes
buffer = io.BytesIO()
img.save(buffer, format="PNG")
png_bytes = buffer.getvalue()

st.subheader("Test 1: PIL image")
st.image(img, caption="PIL image test")

st.subheader("Test 2: PNG bytes")
st.image(png_bytes, caption="PNG bytes test")

st.success("If both images appear, Streamlit image rendering works.")