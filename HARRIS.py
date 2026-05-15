import cv2
import numpy as np
from matplotlib import pyplot as plt

# Read image
img = cv2.imread("image.jpg")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

gray = np.float32(gray)

# Harris corner detection
corners = cv2.cornerHarris(gray, 2, 3, 0.04)

# Dilate result
corners = cv2.dilate(corners, None)

# Mark corners
img[corners > 0.01 * corners.max()] = [0,0,255]

# Convert to RGB
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Display
plt.imshow(img)
plt.title("Harris Corner Detection")
plt.axis('off')
plt.show()