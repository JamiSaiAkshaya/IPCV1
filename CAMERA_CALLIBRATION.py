import cv2
import numpy as np

# Read image
img = cv2.imread('chessboard.jpg')

# Convert to grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Chessboard size
size = (7, 7)

# Find chessboard corners
ret, corners = cv2.findChessboardCorners(gray, size, None)

# If corners found
if ret == True:

    # Draw corners
    cv2.drawChessboardCorners(img, size, corners, ret)

    print("Chessboard corners detected")

else:
    print("Corners not detected")

# Show image
cv2.imshow("Calibration", img)

cv2.waitKey(0)
cv2.destroyAllWindows()