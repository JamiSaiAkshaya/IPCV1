import cv2

# Start webcam
cap = cv2.VideoCapture(0)

# Read first frame
ret, frame1 = cap.read()

# Convert first frame to grayscale
gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)

while True:

    # Read current frame
    ret, frame2 = cap.read()

    # Convert to grayscale
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

    # Find difference
    diff = cv2.absdiff(gray1, gray2)

    # Apply threshold
    _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)

    # Show motion
    cv2.imshow("Motion Tracking", thresh)

    # Update previous frame
    gray1 = gray2

    # Exit on ESC key
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()