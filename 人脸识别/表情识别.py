import numpy as np
import dlib
import cv2
from sklearn.metrics.pairwise import \
    euclidean_distances  # 计算欧氏距离  pip install scikit-learn -i https://pypi.tuna.tsinghua.edu.cn/simple
from PIL import Image, ImageDraw, ImageFont  # pip install pillow -i https://pypi.tuna.tsinghua.edu.cn/simple


def MAR(shape):  # 计算嘴的宽高比
    A = euclidean_distances(shape[50].reshape(1, 2), shape[58].reshape(1, 2))
    B = euclidean_distances(shape[51].reshape(1, 2), shape[57].reshape(1, 2))
    C = euclidean_distances(shape[52].reshape(1, 2), shape[56].reshape(1, 2))
    D = euclidean_distances(shape[48].reshape(1, 2), shape[54].reshape(1, 2))
    return ((A + B + C) / 3) / D


def MJR(shape):  # 计算嘴宽度、脸颊宽度的比值
    M = euclidean_distances(shape[48].reshape(1, 2), shape[54].reshape(1, 2))  # 嘴宽度
    J = euclidean_distances(shape[3].reshape(1, 2), shape[13].reshape(1, 2))  # 下颌的宽度
    return M / J


# 【补充】因为图片中该函数被折叠，这里给出标准实现：在OpenCV图像上绘制中文
def cv2AddChineseText(img, text, position, textColor=(0, 255, 0), textSize=30):
    if (isinstance(img, np.ndarray)):  # 判断是否OpenCV图片类型
        img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    # 创建一个可以在给定图像上绘图的对象
    draw = ImageDraw.Draw(img)
    # 字体的格式
    try:
        # 这里使用的是Windows系统自带的中文字体，如果是Mac或Linux请替换为对应的字体路径
        fontStyle = ImageFont.truetype("simsun.ttc", textSize, encoding="utf-8")
    except IOError:
        fontStyle = ImageFont.load_default()
    # 绘制文本
    draw.text(position, text, textColor, font=fontStyle)
    # 转换回OpenCV格式
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


detector = dlib.get_frontal_face_detector()  # 构造脸部位置检测器
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")  # 读取人脸关键点定位模型

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:  # 如果读取不到摄像头画面，退出循环
        break

    faces = detector(frame, 0)  # 获取图片中全部人脸位置
    for face in faces:
        shape = predictor(frame, face)  # 获取关键点
        # 将关键点转换为坐标(x,y)的形式
        shape = np.array([[p.x, p.y] for p in shape.parts()])

        mar = MAR(shape)  # 计算嘴部的高宽比
        mjr = MJR(shape)  # 计算"嘴宽/脸颊宽"

        result = "正常"  # 默认是正常表情
        print("mar", mar, "\tmjr", mjr)  # 测试一下实际值，可以根据该值确定

        if mar > 0.5:  # 可更具项目要求调整阈值
            result = "大笑"
        elif mjr > 0.45:  # 超过阈值为微笑
            result = "微笑"

        # frame = cv2AddChineseText(frame, result, (50, 100)) # 输出中文 (原图注释)
        # cv2.putText() # 输出英文 (原图注释)

        mouthHull = cv2.convexHull(shape[48:61])  # 嘴型构造凸包
        frame = cv2AddChineseText(frame, result, mouthHull[0, 0])  # 多人脸

        cv2.drawContours(frame, [mouthHull], -1, (0, 255, 0), 1)

    cv2.imshow("Frame", frame)
    if cv2.waitKey(1) == 27:  # 按下 ESC 键退出
        break

cv2.destroyAllWindows()
cap.release()