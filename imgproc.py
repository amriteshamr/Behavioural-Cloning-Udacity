from PIL import Image
import numpy as np

# Load your image
img = Image.open("center_2025_12_05_22_13_26_655.jpg")
img = img.convert("RGB")
img_arr = np.asarray(img)

# Crop top 60px and bottom 25px
cropped = img_arr[60:-25, :, :]

# Resize to (200, 66) – NVIDIA model input size
processed = Image.fromarray(cropped).resize((200, 66))

# Save or show the final processed image
processed.save("preprocessed_output.png")
processed.show()
