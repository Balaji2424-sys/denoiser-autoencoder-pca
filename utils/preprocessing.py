from torchvision import transforms

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),  # ✅ FORCE grayscale
    transforms.Resize((28, 28)),                 # ✅ MATCH MODEL
    transforms.ToTensor()
])