import streamlit as st
import numpy as np
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity


from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.models import Model

# Page settings
st.set_page_config(page_title="Fashion Recommender", layout="wide")

st.title("👗 Fashion Recommendation System")
st.write("Upload a fashion image to get similar product recommendations")

# Load model
@st.cache_resource
def load_model():
    base_model = ResNet50(
        weights="imagenet",
        include_top=False,
        pooling="avg",
        input_shape=(224,224,3)
    )
    return Model(inputs=base_model.input, outputs=base_model.output)

model = load_model()

# Load features
@st.cache_data
def load_data():
    features = np.load("features.npy")
    paths = np.load("paths.npy", allow_pickle=True)
    return features, paths

features, paths = load_data()

# Feature extraction
def extract_features(img):
    img = img.resize((224,224))
    img_array = np.array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)
    feature = model.predict(img_array, verbose=0)
    return feature.flatten()

# Recommendation function
def recommend(feature_vector, top_n=5):
    similarity = cosine_similarity([feature_vector], features)[0]
    indices = similarity.argsort()[-top_n-1:-1][::-1]
    return indices

# Upload image
uploaded_file = st.file_uploader(
    "📤 Upload a fashion image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    col1, col2 = st.columns([1,3])

    with col1:
        img = Image.open(uploaded_file).convert("RGB")
        st.image(img, caption="Uploaded Image", use_container_width=True)

    with st.spinner("🔎 Finding similar fashion products..."):
        query_feature = extract_features(img)
        indices = recommend(query_feature)

    st.subheader("✨ Recommended Products")

    cols = st.columns(5)
    for i, idx in enumerate(indices):
        with cols[i]:
            rec_img = Image.open(paths[idx])
            st.image(rec_img, use_container_width=True)
