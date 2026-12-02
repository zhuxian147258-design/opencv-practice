"""
作业：
调用你的摄像头，要求完成以下操作：
chapters、将每一帧画面转换为灰度图，然后实现canny边缘检测。（适当调整参数，避免出现大部分线段断开的情况）
2、在灰度图的基础再上进行Sobel边缘检测，然后再对Sobel图像进行反向二值化
  （阈值设为 40，最大值设为 255，要求像素值低于40的变255，其他情况变0）。

#参考：   选项              像素值>thresh        其他情况
# cv2.THRESH_BINARY         maxval              0
# cv2.THRESH_BINARY_INV         0               maxval
# cv2.THRESH_TRUNC          thresh              当前灰度值
# cv2.THRESH_TOZERO         当前灰度值           0
# cv2.THRESH_TOZERO_INV         0               当前灰度值

3、同时弹出三个窗口，分别展示canny、Sobel画面和反向二值化后的Sobel画面。

"""
import cv2
import numpy as np
import matplotlib.pyplot as plt
cap = cv2.VideoCapture(0)

while True:
    # 获取当前摄像头帧
    ret, frames = cap.read()
    if ret:
        # BGR转灰度
        frame = cv2.cvtColor(frames,cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(frame,(5, 5),0)
        # 边缘检测
        canny = cv2.Canny(frame,50,150)
        sobelx = cv2.Sobel(blur,cv2.CV_64F,1,0,ksize=3)
        sobely = cv2.Sobel(blur,cv2.CV_64F,0,1,ksize=3)
        sobelx = cv2.convertScaleAbs(sobelx)
        sobely = cv2.convertScaleAbs(sobely)
        sobel = cv2.addWeighted(sobelx,0.5,sobely,0.5,0)

        ret1, thresh = cv2.threshold(sobel,40,255,0)
        ret2, binary = cv2.threshold(sobel,40,255,cv2.THRESH_BINARY_INV)
        cv2.imshow('canny',canny)
        cv2.imshow('binary',binary)
        cv2.imshow('thresh',thresh)
        # cv2.imshow('frame', frame)
    # 按q退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()