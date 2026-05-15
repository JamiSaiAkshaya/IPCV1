import cv2

# Read images
img1 = cv2.imread('img1.jpg', 0)
img2 = cv2.imread('img2.jpg', 0)

# ORB detector
orb = cv2.ORB_create()

# Find keypoints and descriptors
kp1, des1 = orb.detectAndCompute(img1, None)
kp2, des2 = orb.detectAndCompute(img2, None)

# Matcher
bf = cv2.BFMatcher(cv2.NORM_HAMMING)

# Match features
matches = bf.match(des1, des2)

# Draw matches
result = cv2.drawMatches(
    img1, kp1,
    img2, kp2,
    matches[:20], None
)

# Show output
cv2.imshow("Feature Matching", result)

cv2.waitKey(0)
cv2.destroyAllWindows()