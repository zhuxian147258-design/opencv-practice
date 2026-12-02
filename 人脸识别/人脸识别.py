import cv2
import dlib

# get_frontal_face_detector() 生成人脸检测器
# 使用HOG算法、线性分类器、金字塔图像结构和滑动窗口检测等技术。
# 比opencv提供的harr级联分类器效果更好
detector = dlib.get_frontal_face_detector() # 构造脸部位置检测器HOG
img = cv2.imread("hg.png")
img = cv2.resize(img, (500, 500))
# faces = detector(image, n) 使用人脸检测器返回检测到的人脸框
# 参数: image: 待检测的可能含有人脸的图像。
# 参数n: 表示采用上采样的次数。上采样会让图像变大，能够检测到更多人脸对象，提高小人脸的检测效果
# 通常建议将此参数设置为 0 或 1。较大的值会增加检测的准确性，但会降低处理速度。
# 返回值faces: 返回检测图像中的所有脸框。
faces = detector(img, 0)
for face in faces:  # 对每个人脸框进行逐个处理
    # 获取人脸框的坐标
    x1 = face.left()
    y1 = face.top()
    x2 = face.right()
    y2 = face.bottom()
    # 绘制人脸框
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

# 显示捕获到的各个人脸框
cv2.imshow("result", img)
cv2.waitKey(0)
cv2.destroyAllWindows()