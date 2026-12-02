'''
一张名为fan.jpg的图片，现要求使用 Python 结合 OpenCV 库编写代码实现以下功能：
（1）读取名为fan.jpg的图片，将尺寸设置为宽640，高480，然后逆时针旋转90度；
（2）使用Canny边缘检测提取（1）处理后的边缘；
（3）在提取边缘的基础上，查找轮廓并选取扇子的外轮廓，生成相应的掩模；
（4）将步骤 1 处理后的图像与步骤 3 生成的掩模执行按位与操作，提取扇子区域图像，最终将结果保存为shanzi.png文件
'''

import cv2
import numpy as np
image = cv2.imread('fan.jpg')
image = cv2.resize(image, (640, 480))
img = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
cv2.imshow('img',img)
cv2.waitKey(0)

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
edges = cv2.Canny(gray, 100, 200)
cv2.imshow("Canny", edges)
cv2.waitKey(0)


# 查找轮廓
contours, hierarchy = cv2.findContours(
    edges,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)
# 创建黑色掩模
mask = np.zeros_like(gray)
# 选择面积最大的轮廓，也就是扇子的外轮廓
cnt = max(contours, key=cv2.contourArea)
# 将扇子外轮廓填充为白色
cv2.drawContours(mask, [cnt], -1, 255, -1)
# 显示掩模
cv2.imshow("Mask", mask)
cv2.waitKey(0)





# 将步骤1处理后的图像与掩模进行按位与操作
result = cv2.bitwise_and(img, img, mask=mask)
# 保存结果
cv2.imwrite("shanzi.png", result)
# 显示结果
cv2.imshow("Shanzi", result)
cv2.waitKey(0)
cv2.destroyAllWindows()