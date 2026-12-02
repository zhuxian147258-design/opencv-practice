import numpy as np
import argparse  # python内置库
import cv2
import myutils

ap = argparse.ArgumentParser()  # 创建ArgumentParser 对象，这个对象将用于定义和解析命令参数
ap.add_argument( "-i", "--image", required=True,
                help="path to input image")
ap.add_argument( "-t", "--template", required=True,
                help="path to template OCR-A image")
args = vars(ap.parse_args())  # vars()是Python中的一个内置函数，用于返回对象的属性和值的字典。

# 指定信用卡类型
FIRST_NUMBER = {"3": "American Express",
                "4": "Visa",
                "5": "MasterCard",
                "6": "Discover Card"}

def cv_show(name, img):  # 绘图展示
    cv2.imshow(name, img)
    cv2.waitKey(0)


'''---------信用卡的图像处理-------------'''
# 读取输入图像，预处理
image = cv2.imread(args["template"])
cv_show('image', image)
image = myutils.resize(image, width=300) # 设置图像的大小
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
cv_show('gray', gray)

# 顶帽操作，突出图像中的亮细节，清除背景，原因是背景颜色变化小，不被腐蚀掉。
rectKernel = cv2.getStructuringElement(cv2.MORPH_RECT, ksize= (9, 3)) # 初始化卷积核
sqKernel = cv2.getStructuringElement(cv2.MORPH_RECT, ksize= (5, 5))
tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, rectKernel) # 顶帽 = 原始图像 - 开运算结果(先腐蚀后膨胀)
# open = cv2.morphologyEx(gray, cv2.MORPH_OPEN, rectKernel) # 开运算结果(先腐蚀后膨胀)
# cv_show( name='open', open)
cv_show('tophat', tophat)

# -------找到数字边框--------
# 1、通过闭操作（先膨胀，再腐蚀）将数字连在一起
closeX = cv2.morphologyEx(tophat, cv2.MORPH_CLOSE, rectKernel)
cv_show('closeX', closeX)

# THRESH_OTSU会自动寻找合适的阈值，适合双峰，需把阈值参数设置为0
thresh = cv2.threshold(closeX,  0,  255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
cv_show( 'thresh', thresh)

# 再来一个闭操作
thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, sqKernel) # 再来一个闭操作
cv_show( 'close2', thresh)

# 计算轮廓
cnts= cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
cnts_img = image.copy()
cv2.drawContours(cnts_img, cnts, -1,  (0, 0, 255),  3)
cv_show( 'cnts_img', cnts_img)

# 遍历轮廓，找到数字部分像素区域
locs = []
for c in cnts:
    (x, y, w, h) = cv2.boundingRect(c) # 计算外接矩形
    ar = w / float(h)
    # 选择合适的区域，根据实际任务来。
    if 2.5 < ar < 4.0:
        if (40 < w < 55) and (10 < h < 20): # 符合的留下来
            locs.append((x, y, w, h))

# 将符合的轮廓从左到右排序
locs = sorted(locs, key=lambda x: x[0])
print(locs)