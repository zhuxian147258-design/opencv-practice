import cv2
import numpy as np
sun = cv2.imread('../sun.png')
cv2.imshow( 'src',sun)
# cv2.waitKey(0)
kernel = np.ones( (3,3),np.uint8) #设置kenenel大小, 核改为5*5试试
erosion_1 = cv2.erode(sun,kernel,iterations=10) #iterations为5试试
cv2.imshow('erosion_1',erosion_1)
cv2.waitKey(0)

# 
##2、图像膨胀
# 函数为:
# # cv2.dilate(img, kernel, iterations)
##参数含义:
##img-目标图片
##kernel- 进行操作的内核，默认为3x3的矩阵
##iterations - 膨胀次数，默认为1
wenzi = cv2.imread('wenzi.png')
cv2.imshow( 'src1',wenzi)
# cv2.waitKey(0)
kernel = np.ones( (2,2),np.uint8) #设置kenenel大小
wenzi_new = cv2.dilate (wenzi, kernel,iterations=2)
cv2.imshow( 'wenzi_new',wenzi_new)
cv2.waitKey(0)
cv2.destroyAllWindows()