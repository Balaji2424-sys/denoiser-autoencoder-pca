import torch
import numpy as np

def add_gaussian_noise(img, noise_factor=0.5):
    noisy = img + noise_factor * torch.randn_like(img)
    return torch.clamp(noisy, 0., 1.)

def add_salt_pepper_noise(img, prob=0.05):
    img_np = img.cpu().numpy()

    noisy = img_np.copy()
    rnd = np.random.rand(*img_np.shape)

    noisy[rnd < prob] = 0
    noisy[rnd > 1 - prob] = 1

    return torch.tensor(noisy, dtype=torch.float32)