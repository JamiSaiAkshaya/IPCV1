from ultralytics import YOLO
import cv2

# Load YOLO model
model = YOLO("yolov8n.pt")

# Read input image
img = cv2.imread("image.jpg")

# Perform object detection
results = model(img)

# Get result image with boxes
output = results[0].plot()

# Print detected object names
print("Detected Objects:")

for box in results[0].boxes:

    # Get class id
    class_id = int(box.cls[0])

    # Get class name
    class_name = model.names[class_id]

    print(class_name)

# Show output image
cv2.imshow("YOLO Object Detection", output)

# Save output image
cv2.imwrite("output.jpg", output)

cv2.waitKey(0)
cv2.destroyAllWindows()