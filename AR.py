import cv2
import numpy as np

# Load reference image
reference = cv2.imread('marker.jpg', 0)

# Initialize ORB detector
orb = cv2.ORB_create()

# Detect keypoints and descriptors in reference image
kp1, des1 = orb.detectAndCompute(reference, None)

# Start webcam
cap = cv2.VideoCapture(0)

# BFMatcher object
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

while True:

    # Read webcam frame
    ret, frame = cap.read()

    # Convert frame to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect features in webcam frame
    kp2, des2 = orb.detectAndCompute(gray, None)

    # Match descriptors
    matches = bf.match(des1, des2)

    # Sort matches by distance
    matches = sorted(matches, key=lambda x: x.distance)

    # Draw first 30 matches
    result = cv2.drawMatches(
        reference, kp1,
        frame, kp2,
        matches[:30],
        None,
        flags=2
    )

    # Display result
    cv2.imshow("AR Feature Matching", result)

    # Exit on ESC key
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()