import cv2
from matplotlib import pyplot as plt

# Read image
img = cv2.imread("image.jpg", 0)

# Sobel X and Y
sobelx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
sobely = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)

# Display
plt.subplot(1,3,1)
plt.imshow(img, cmap='gray')
plt.title("Original")

plt.subplot(1,3,2)
plt.imshow(sobelx, cmap='gray')
plt.title("Sobel X")

plt.subplot(1,3,3)
plt.imshow(sobely, cmap='gray')
plt.title("Sobel Y")

plt.show()