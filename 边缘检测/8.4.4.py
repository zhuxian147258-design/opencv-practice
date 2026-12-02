import cv2
zl = cv2.imread('../3.png', 0)#不用灰度试试效果
zl_x_64 = cv2.Sobel(zl,cv2.CV_64F,dx=1,dy=0)#默认int8改为float64,可保存负数
cv2.imshow('zl_x_64',zl_x_64)
zl_x_full=cv2.convertScaleAbs(zl_x_64)#转换为绝对值，负数转换为正数
cv2.imshow('zl_x_full',zl_x_full)
zl_y_64 = cv2.Sobel(zl,cv2.CV_64F, dx=0,dy=1)#默int8改为float64, 可保存负数
cv2.imshow('zl_y_64',zl_y_64)
zl_y_full=cv2.convertScaleAbs(zl_y_64)#转换为绝对值，负数转换为正数
cv2.imshow('zl_y_full',zl_y_full)
zl_xy_sobel_full = cv2.addWeighted(zl_x_full,  1,zl_y_full, 1,0)
cv2.imshow('zl_xy_sobel_full',zl_xy_sobel_full)
cv2.waitKey(0)

