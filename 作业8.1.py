

import cv2
# 读取图片
a = cv2.imread('3.png', cv2.IMREAD_GRAYSCALE)
b = cv2.imread('3.png')
# 调整大小
a = cv2.resize(a, (640,480))
b = cv2.resize(b, (640,480))
# 打开摄像头
cap = cv2.VideoCapture(0)
while True:
    # 获取当前摄像头帧
    ret, frames = cap.read()
    if ret:
        # BGR转灰度
        frame = cv2.cvtColor(frames,cv2.COLOR_BGR2GRAY)
        # 图像融合
        c = cv2.addWeighted(a,0.5,frame,0.5,0)
        d = cv2.addWeighted(b, 0.5, frames, 0.5, 0)
        cv2.imshow("mix", c)
        cv2.imshow("mix2", d)
    # 按q退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()

#
# import cv2
# import numpy as np
#
# def add_peppersalt_noise(image):
#     result = image.copy()
#     for i in range(5000):
#         x = np.random.randint(0, image.shape[0])
#         y = np.random.randint(0, image.shape[chapters])
#         if np.random.randint(0,2):
#             result[x,y] = 255
#         else:
#             result[x,y] = 0
#     return result
#
# cap = cv2.VideoCapture("test.avi")
# while True:
#     ret, frame = cap.read()
#     if not ret:
#         break
#     # 添加椒盐噪声后的处理
#     noise = add_peppersalt_noise(frame)
#     smooth = cv2.medianBlur(frame, 5)
#     cv2.imshow("original", frame)
#     cv2.imshow("smooth", smooth)
#     cv2.imshow("noise", noise)
#     if cv2.waitKey(30) == ord('q'):
#         break
# cap.release()
# cv2.destroyAllWindows()