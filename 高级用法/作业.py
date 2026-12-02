"""
现有一张名为img.jpg的彩色图像，请使用 Python 结合 OpenCV 和 Matplotlib 库编写代码完成以下操作：
1、读取img.jpg图像，将图像的宽、高均缩小为原来的 0.1 倍，并显示缩放后的原始图像；
2、将彩色图像分割为蓝色(B)、绿色(G)、红色(R)三个独立的单通道图像；
3、分别对三个单通道图像进行直方图均衡化处理，再将处理后的三个通道合并为一张彩色均衡化图像；
4、使用水平拼接方式，将原始缩放图像与直方图均衡化后的图像拼接并显示；
5、使用 Matplotlib 库绘制1 行 2 列的子图：左侧子图绘制原始图像的 B、G、R 三通道直方图，右侧子图绘制直方图均衡化后图像的 B、G、R 三通道直方图，并展示对比结果。
"""
import cv2
import numpy as np
import matplotlib.pyplot as plt
#读取图像和缩小
image = cv2.imread('img.jpg')
small = cv2.resize(image, None, fx=0.1, fy=0.1)
cv2.imshow('small',small)
cv2.waitKey(0)

#分割图像
B, G, R = cv2.split(small)
cv2.imshow("Blue", B)
cv2.imshow("Green", G)
cv2.imshow("Red", R)
cv2.waitKey(0)

#直方图均衡化处理
equalB = cv2.equalizeHist(B)
equalG = cv2.equalizeHist(G)
equalR = cv2.equalizeHist(R)
cv2.imshow("Blue and Green", equalB)
cv2.imshow("Red & Blue", equalG)
cv2.imshow("Green & Red", equalR)
cv2.waitKey(0)

#并为一张彩色均衡化图像
result = cv2.merge((equalB, equalG, equalR))
cv2.imshow("Result", result)
cv2.waitKey(0)

#使用水平拼接方式，将原始缩放图像与直方图均衡化后的图像拼接并显示
img_result = cv2.hconcat([small,result])
cv2.imshow("Result",img_result)
cv2.waitKey(0)

#绘制1行2列子图
plt.subplot(1, 2, 1)
plt.imshow(small)
plt.subplot(1, 2, 2)
plt.imshow(result)
plt.show()

plt.hist(B.ravel(), 256)
plt.hist(G.ravel(), 256)
plt.hist(R.ravel(), 256)

plt.title("Original")

plt.subplot(1, 2, 2)

plt.hist(equalB.ravel(), 256)
plt.hist(equalG.ravel(), 256)
plt.hist(equalR.ravel(), 256)

plt.title("Equalized")

plt.show()





