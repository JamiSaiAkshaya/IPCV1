import cv2
from matplotlib import pyplot as plt

# Read image
img = cv2.imread("image.jpg", 0)

# Canny edge detection
edges = cv2.Canny(img, 100, 200)

# Display
plt.subplot(1,2,1)
plt.imshow(img, cmap='gray')
plt.title("Original")

plt.subplot(1,2,2)
plt.imshow(edges, cmap='gray')
plt.title("Canny Edge")

plt.show()