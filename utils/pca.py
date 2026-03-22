import numpy as np
from sklearn.decomposition import PCA

def pca_denoise(image):
    flat = image.reshape(1, -1)

    # ✅ FIX: For single image, only 1 component allowed
    n_components = 1

    pca = PCA(n_components=n_components)
    transformed = pca.fit_transform(flat)
    reconstructed = pca.inverse_transform(transformed)

    return reconstructed.reshape(28, 28)