import cv2
import numpy as np

# Read left and right stereo images
left_image = cv2.imread('left.jpg', 0)
right_image = cv2.imread('right.jpg', 0)

# Check whether images are loaded
if left_image is None or right_image is None:
    print("Error loading images")
    exit()

# Create StereoBM object
stereo = cv2.StereoBM_create(
    numDisparities=64,
    blockSize=15
)

# Compute disparity map
disparity = stereo.compute(left_image, right_image)

# Normalize disparity map for better display
disparity_normalized = cv2.normalize(
    disparity,
    None,
    alpha=0,
    beta=255,
    norm_type=cv2.NORM_MINMAX
)

# Convert to uint8
disparity_normalized = np.uint8(disparity_normalized)

# Display images
cv2.imshow("Left Image", left_image)
cv2.imshow("Right Image", right_image)
cv2.imshow("Disparity Map", disparity_normalized)

cv2.waitKey(0)
cv2.destroyAllWindows()