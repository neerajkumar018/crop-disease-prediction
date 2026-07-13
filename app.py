import streamlit as st
from PIL import Image
import time
from src.predict import predict_crop_disease

# Page Config (Professional Look)
st.set_page_config(
    page_title="AgroShield AI | Crop Disease Diagnostics",
    page_icon="🌱",
    layout="centered"
)

# Custom Treatment Recommendations Map (Expert Layer)
REMEDIES = {
    "Tomato - Healthy": "Your crop looks excellent! Maintain current irrigation and monitoring schedule.",
    "Tomato - Early Blight": "Apply copper-based fungicides. Remove lower infected leaves to prevent upward splash.",
    "Potato - Late Blight": "Ensure proper field drainage. Apply systemic fungicides immediately if outbreak spreads.",
    "Corn - Common Rust": "Plant rust-resistant hybrids next cycle. Apply authorized foliar fungicides early.",
    "Apple - Black Rot": "Prune out dead wood and mummified fruits during dormancy. Apply protective fungicides."
}

# UI Header
st.title("🌱 AgroShield Diagnostics Platform")
st.markdown("### Enterprise-Grade Crop Health Classification System")
st.write("Upload a high-resolution leaf image to execute neural network inference.")

st.divider()

# File Uploader Widget
uploaded_file = st.file_uploader("Choose a leaf image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display preview
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Specimen Preview", width=350)
    
    st.write("")
 # Save target temporarily for inference pipeline (Fixed for PNG/RGBA format)
    temp_path = "temp_specimen.jpg"
    if image.mode in ("RGBA", "P"):
        image = image.convert("RGB")
    image.save(temp_path, "JPEG")
    
    # Analysis button trigger
    if st.button("Run Diagnostic Scan", type="primary"):
        with st.spinner("Executing ResNet18 Backbone Inference..."):
            time.sleep(1.2)  # Professional processing delay feel
            
            # Call our prediction engine
            result = predict_crop_disease(temp_path)
            
        if result:
            st.success("Diagnostic Scan Complete!")
            
            # Beautiful metrics display
            col1, col2 = st.columns(2)
            with col1:
                st.metric(label="Identified Condition", value=result["prediction"])
            with col2:
                st.metric(label="Model Confidence Score", value=result["confidence"])
                
            # Remediation System Output
            st.warning("📋 **Recommended Agronomic Action Plan:**")
            st.info(REMEDIES.get(result["prediction"], "Consult local agricultural extension office for verified treatments."))
