# test_detection.py - Run this first to verify detection works
import cv2
import numpy as np
from PIL import ImageGrab

screenshot = ImageGrab.grab()
frame = cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)
hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

# Test food detection
lower = np.array([0, 100, 100])
upper = np.array([180, 255, 255])
mask = cv2.inRange(hsv, lower, upper)

cv2.imshow("Food Detection", mask)
cv2.imshow("Original", frame)
cv2.waitKey(0)
cv2.destroyAllWindows()
