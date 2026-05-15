import cv2
import numpy as np

# Read image
img = cv2.imread('person.jpg')

# Convert to HSV
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

# Skin color range
lower = np.array([0, 20, 70], dtype=np.uint8)
upper = np.array([20, 255, 255], dtype=np.uint8)

# Create mask
mask = cv2.inRange(hsv, lower, upper)

# Extract skin region
skin = cv2.bitwise_and(img, img, mask=mask)

# Show outputs
cv2.imshow("Original Image", img)
cv2.imshow("Skin Mask", mask)
cv2.imshow("Skin Detection", skin)

cv2.waitKey(0)
cv2.destroyAllWindows()