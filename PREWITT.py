import cv2
import numpy as np
from matplotlib import pyplot as plt

# Read image
img = cv2.imread("image.jpg", 0)

# Prewitt kernels
kernelx = np.array([[1,0,-1],
                    [1,0,-1],
                    [1,0,-1]])

kernely = np.array([[1,1,1],
                    [0,0,0],
                    [-1,-1,-1]])

# Apply filter
prewittx = cv2.filter2D(img, -1, kernelx)
prewitty = cv2.filter2D(img, -1, kernely)

# Display
plt.subplot(1,3,1)
plt.imshow(img, cmap='gray')
plt.title("Original")

plt.subplot(1,3,2)
plt.imshow(prewittx, cmap='gray')
plt.title("Prewitt X")

plt.subplot(1,3,3)
plt.imshow(prewitty, cmap='gray')
plt.title("Prewitt Y")

plt.show()