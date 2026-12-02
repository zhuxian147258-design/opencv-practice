import cv2
zl = cv2.imread('zl.png',cv2.IMREAD_GRAYSCALE)
a = cv2.resize(zl, (640,480))
zl_x_64 = cv2.Sobel(a,cv2.CV_64F,dx=1,dy=0)#默认int8改为float64,可保存负数
zl_x_full=cv2.convertScaleAbs(zl_x_64)#转换为绝对值，负数转换为正数
zl_y_64 = cv2.Sobel(a,cv2.CV_64F, dx=0,dy=1)#默int8改为float64, 可保存负数
zl_y_full=cv2.convertScaleAbs(zl_y_64)#转换为绝对值，负数转换为正数
zl_xy_sobel_full = cv2.addWeighted(zl_x_full,  1,zl_y_full, 1,0)
Zl = cv2.imread( 'zl.png',cv2.IMREAD_GRAYSCALE)
zl_lap = cv2.Laplacian(a,cv2.CV_64F,ksize=3)
zl_lap_full =cv2.convertScaleAbs(zl_lap)#转换为绝对值，负数转换为正数
cv2.imshow( 'zl_lap_full',zl_lap_full)
zl = cv2.imread ( 'zl.png',cv2.IMREAD_GRAYSCALE)
cv2.imshow(  'zl',a)
zl_canny = cv2.Canny (a,  100, 150)#低, 高
cv2.imshow( 'zl_canny',zl_canny)
cv2.waitKey(0)