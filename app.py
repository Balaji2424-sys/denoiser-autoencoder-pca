import streamlit as st
import torch
import numpy as np
from PIL import Image
import io
import matplotlib.pyplot as plt

from model.autoencoder import load_model
from utils.preprocessing import transform
from utils.noise import add_gaussian_noise, add_salt_pepper_noise
from utils.pca import pca_denoise
from utils.metrics import mse, psnr, compute_ssim

# -----------------------------
# Load Model
# -----------------------------
model = load_model("model/model.pth")

# -----------------------------
# Convert numpy → image
# -----------------------------
def convert_to_image(img_np):
    img = (img_np * 255).astype(np.uint8)
    pil_img = Image.fromarray(img)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return buf.getvalue()

# -----------------------------
# UI
# -----------------------------
st.title("🧠 Image Denoising App")
st.write("Autoencoder vs PCA Comparison")

uploaded_file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])

noise_type = st.selectbox("Noise Type", ["Gaussian", "Salt & Pepper"])
noise_level = st.slider("Noise Level", 0.1, 1.0, 0.5)

# -----------------------------
# Processing
# -----------------------------
if uploaded_file:
    image = Image.open(uploaded_file)

    # Preprocess
    img_tensor = transform(image).unsqueeze(0).float()

    # Add Noise
    if noise_type == "Gaussian":
        noisy = add_gaussian_noise(img_tensor, noise_level)
    else:
        noisy = add_salt_pepper_noise(img_tensor)

    noisy = noisy.float()

    # Autoencoder
    with torch.no_grad():
        ae_output = model(noisy)

    # Convert to numpy
    original_np = img_tensor.squeeze().numpy()
    noisy_np = noisy.squeeze().numpy()
    ae_np = ae_output.squeeze().numpy()

    # PCA
    pca_output = pca_denoise(noisy_np)
    pca_output = np.clip(pca_output, 0, 1)  # ✅ avoid weird values

    # -----------------------------
    # Metrics
    # -----------------------------
    ae_mse = mse(original_np, ae_np)
    ae_psnr = psnr(original_np, ae_np)
    ae_ssim = compute_ssim(original_np, ae_np)

    pca_mse = mse(original_np, pca_output)
    pca_psnr = psnr(original_np, pca_output)
    pca_ssim = compute_ssim(original_np, pca_output)

    st.subheader("📊 Metrics")

    col1, col2 = st.columns(2)

    with col1:
        st.write("### Autoencoder")
        st.write(f"MSE: {ae_mse:.5f}")
        st.write(f"PSNR: {ae_psnr:.2f}")
        st.write(f"SSIM: {ae_ssim:.4f}")

    with col2:
        st.write("### PCA")
        st.write(f"MSE: {pca_mse:.5f}")
        st.write(f"PSNR: {pca_psnr:.2f}")
        st.write(f"SSIM: {pca_ssim:.4f}")

    # -----------------------------
    # Graph
    # -----------------------------
    st.subheader("📈 Comparison Graph")

    metrics_names = ["MSE", "PSNR", "SSIM"]
    ae_vals = [ae_mse, ae_psnr, ae_ssim]
    pca_vals = [pca_mse, pca_psnr, pca_ssim]

    x = np.arange(len(metrics_names))

    fig, ax = plt.subplots()
    ax.bar(x - 0.2, ae_vals, 0.4, label="Autoencoder")
    ax.bar(x + 0.2, pca_vals, 0.4, label="PCA")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names)
    ax.legend()

    st.pyplot(fig)

    # -----------------------------
    # Images
    # -----------------------------
    st.subheader("🖼 Results")

    c1, c2, c3, c4 = st.columns(4)

    c1.image(original_np, caption="Original", clamp=True)
    c2.image(noisy_np, caption="Noisy", clamp=True)
    c3.image(ae_np, caption="Autoencoder", clamp=True)
    c4.image(pca_output, caption="PCA", clamp=True)

    # -----------------------------
    # Download
    # -----------------------------
    st.subheader("⬇️ Download")

    ae_bytes = convert_to_image(ae_np)
    pca_bytes = convert_to_image(pca_output)

    d1, d2 = st.columns(2)

    with d1:
        st.download_button("Download AE Output", ae_bytes, "ae_output.png")

    with d2:
        st.download_button("Download PCA Output", pca_bytes, "pca_output.png")