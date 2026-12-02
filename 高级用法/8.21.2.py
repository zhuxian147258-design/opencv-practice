import cv2
import numpy as np
import matplotlib.pyplot as plt


phone = cv2.imread("phone.png")
# 创建黑色mask
mask = np.zeros(phone.shape[:2], dtype=np.uint8)
cv2.rectangle(mask,(50, 50),(300, 300),255,-1)

Phone_mask = cv2.bitwise_and(phone,phone,mask=mask)
cv2.imshow('Phone', Phone_mask)


phone_hist_mask = cv2.calcHist([phone],[0],None,[256],[0,256])
plt.plot(phone_hist_mask)
plt.show(block=False)

import matplotlib.pyplot as plt
black = cv2.imread('black.jpg',cv2.IMREAD_GRAYSCALE)
plt.hist(black.ravel(),bins=256)
plt.show(block=False)

black_equalize = cv2.equalizeHist(black)
plt.hist(black_equalize.ravel(),bins=256)
plt.show(block=False)

res = np.hstack((black,black_equalize))
cv2.imshow('res', res)
plt.pause(3)
cv2.waitKey(0)