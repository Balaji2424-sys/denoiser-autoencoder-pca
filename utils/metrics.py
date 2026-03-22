import numpy as np
from skimage.metrics import structural_similarity as ssim

def mse(img1, img2):
    return np.mean((img1 - img2) ** 2)

def psnr(img1, img2):
    mse_val = mse(img1, img2)
    if mse_val == 0:
        return 100
    return 20 * np.log10(1.0 / np.sqrt(mse_val))

def compute_ssim(img1, img2):
    return ssim(img1, img2, data_range=1.0)