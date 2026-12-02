import cv2
yuan = cv2.imread('yuan.png')# sobel算子
# cv2.Sobel(src, ddepth, dx, dy[, ksize[, scale[, delta[, borderTypel]l])
# 参数:
#src:输入图像
# ddepth:输出图像的深度(可以理解为数据类型)，-1表示与原图像相同的深度
#dx,dy:当组合为dx=chapters,dy=0时求x方向的一阶导数，当组合为dx=0,dy=1时求y方向的一阶导数(如果同时为，通常效果不佳)
# ksize:(可选参数)Sobel算子的大小，必须是1,3,5或者7，默认为3。
cv2.imshow( 'yuan',yuan)
# cv2.waitKey(0)
##x方向上的边缘
yuan_x=cv2.Sobel(yuan,-1,dx=1,dy=0) #数据类型为uint8,所以右侧负数信息保存不了
cv2.imshow( 'yuan_x',yuan_x)
# cv2.waitKey(0)
#x方向上的边缘，包括负数信息(右端)，但显示不出来，因为范围是(0~255)
yuan_x_64 = cv2.Sobel(yuan,cv2.CV_64F,dx=1,dy=0)#默认uint8改为float64,可保存负数
cv2.imshow( 'yuan_x_64',yuan_x_64)
# cv2.waitKey (0)
##x方向上的边缘，包括负数信息，进行取绝对值的操作，右端的负值信息就可以显示出来了
yuan_x_full =cv2.convertScaleAbs(yuan_x_64)#转换为绝对值，负数转换为正数
cv2.imshow(  'yuan_x_full',yuan_x_full)
# cv2.waitKey (0)
##y方向上的边缘
yuan_y = cv2.Sobel(yuan,-1,dx=0,dy=1)
cv2.imshow(  'yuan_y',yuan_y)
# cv2.waitKey(0)
#y方向上的边缘，包括负数信息(下端)，但显示不出来，因为范围是(0~255)
yuan_y_64 = cv2.Sobel(yuan,cv2.CV_64F,dx=0,dy=1)#认int8改float64,保存负数
yuan_y_full =cv2.convertScaleAbs(yuan_y_64)#转换为绝对值，负数转换为正数
cv2.imshow(  'yuan_y_full',yuan_y_full)
# cv2.waitKey(0)
##如果同时使用x，y方向的结果如何呢?(不建议使用!!)
yuan_xy = cv2.Sobel(yuan, -1,dx=1,dy=1)
cv2.imshow(  'yuan_xy',yuan_xy)
# cv2.waitKey(0)
##使用图像加权运算组合x和y方向的2个边缘。
yuan_xy_full = cv2.addWeighted(yuan_x_full,  1,yuan_y_full,  1,  0)
cv2.imshow( 'yuan_xy_full',yuan_xy_full)
cv2.waitKey (0)
cv2.destroyAllWindows()