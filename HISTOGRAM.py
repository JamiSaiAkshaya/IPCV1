import cv2
from matplotlib import pyplot as plt

# Read image in grayscale
img = cv2.imread('image.jpg', 0)

# Histogram Equalization
equalized = cv2.equalizeHist(img)

# Show original image
cv2.imshow("Original Image", img)

# Show equalized image
cv2.imshow("Equalized Image", equalized)

# Histogram of original image
plt.hist(img.ravel(), 256, [0,256])

# Title
plt.title("Histogram")

# Show histogram
plt.show()

cv2.waitKey(0)
cv2.destroyAllWindows()