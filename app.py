#cd "D:\MyDesktop\mlproj_ui"
# streamlit run app.py


import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow import keras
from PIL import Image


# 1. Load Model

@st.cache_resource
def load_model():
    model = keras.models.load_model(
        r"C:\Users\Vikas\covid_diagnosys_project\model_weights\vgg_unfrozen.keras"
    )
    return model



# 2. Preprocessing

def preprocess_image(image: Image.Image):
    image = image.resize((128, 128))   # match training size
    img_array = np.array(image) / 255.0
    if img_array.ndim == 2:  # grayscale → RGB
        img_array = np.stack((img_array,) * 3, axis=-1)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array



# 3. Streamlit UI

def main():
    st.set_page_config(page_title="Pneumonia Detector", layout="centered")
    st.title("Automated Pneumonia Detection")

    st.write("Upload a chest X-ray image to check if it indicates Pneumonia or is Normal.")

    uploaded_file = st.file_uploader("Upload X-ray Image", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded X-ray", use_container_width=True)

        if st.button("Analyze"):
            with st.spinner("Analyzing X-ray..."):
                model = load_model()
                inputs = preprocess_image(image)
                predictions = model.predict(inputs)
                pred_class = np.argmax(predictions, axis=1)[0]
                confidence = np.max(predictions)

            # Display Results
            st.subheader("🔍 Diagnosis Result")
            if pred_class == 0:
                st.error(f"Prediction: ** Classic Case of PNEUMONIA.** ")
            else:
                st.success(f"Prediction: **NORMAL Xray, Has No Abnormalities.** ")


if __name__ == "__main__":
    main()
