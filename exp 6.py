import cv2
import numpy as np

# Read image
img = cv2.imread("wrapping.png")

# Check image
if img is None:
    print("Image not found")
    exit()

# Source points
src = np.float32([
    [420,170],
    [650,150],
    [680,420],
    [400,440]
])

# Destination points
width, height = 300, 420

dst = np.float32([
    [0,0],
    [width,0],
    [width,height],
    [0,height]
])

# Perspective Transformation Matrix
M = cv2.getPerspectiveTransform(src, dst)

# Warp image
warped = cv2.warpPerspective(img, M,
                             (width,height))

# Display images
cv2.imshow("Original Image", img)
cv2.imshow("Warped Image", warped)

cv2.waitKey(0)
cv2.destroyAllWindows()