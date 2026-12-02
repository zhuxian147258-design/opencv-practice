'''关键点定位：表示定位到人脸的眼睛、鼻子、眉毛、轮廓等'''
import numpy as np
import cv2
import dlib

img = cv2.imread("hg.png")  # 读取图像
img = cv2.resize(img, (500, 500))
detector = dlib.get_frontal_face_detector()  # 构造人脸检测器
faces = detector(img, 0)  # 检测人脸

# dlib.shape_predictor载入模型（加载预测器）
# 可以从 https://github.com/davisking/dlib-models 下载
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

for face in faces:  # 获取每一张脸的关键点（实现检测）
    shape = predictor(img, face)  # 获取关键点
    # 将关键点转换为坐标(x,y)的形式
    # landmarks = np.matrix([[p.x, p.y] for p in shape.parts()])
    landmarks = np.array([[p.x, p.y] for p in shape.parts()])

    # 绘制每一张脸的关键点（绘制shape中的每个点）
    for idx, point in enumerate(landmarks):
        # pos = (point[0, 0], point[0, 1]) # 当前关键的坐标
        pos = [point[0], point[1]]  # 当前关键的坐标
        # 针对当前关键点，绘制一个实心圆
        cv2.circle(img, pos, 2, (0, 255, 0), -1)
        # 普通大小的等宽字体
        cv2.putText(img, str(idx), pos, cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (255, 255, 255), 1, cv2.LINE_AA)  # 线条类型：抗锯齿线条。

cv2.imshow("img", img)
cv2.waitKey()
cv2.destroyAllWindows()