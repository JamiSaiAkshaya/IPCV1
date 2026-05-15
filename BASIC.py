import cv2
from matplotlib import pyplot as plt

# Load image
img = cv2.imread("image.jpg")

# Convert BGR to RGB
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Resize image
resize = cv2.resize(img, (300, 300))

# Rotate image
(h, w) = img.shape[:2]
matrix = cv2.getRotationMatrix2D((w//2, h//2), 45, 1)
rotate = cv2.warpAffine(img, matrix, (w, h))

# Blur image
blur = cv2.GaussianBlur(img, (7, 7), 0)

# Display
titles = ['Original', 'Resize', 'Rotate', 'Blur']
images = [img, resize, rotate, blur]

for i in range(4):
    plt.subplot(2,2,i+1)
    plt.imshow(images[i])
    plt.title(titles[i])
    plt.axis('off')

plt.show()