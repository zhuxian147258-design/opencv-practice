import cv2
import numpy as np
zhiwen = cv2.imread('zhiwen.png')
cv2.imshow( 'src2',zhiwen)
# cv2.waitKey(0)
kernel = np.ones( (2,2),np.uint8) #设置kenenel大小
# 作用:平滑物体的轮廓、断开较窄的狭颈并消除细的突出物
zhiwen_new = cv2.morphologyEx(zhiwen,cv2.MORPH_OPEN, kernel) #运算
cv2.imshow( 'zhiwen_new',zhiwen_new)
# cv2.waitKey(0)
zhiwen_duan = cv2.imread('zhiwen_duan.png')
cv2.imshow( 'src3',zhiwen_duan)
# cv2.waitKey(0)
kernel= np.ones( (4,4),np.uint8) #设置kenenel大
zhiwen_new = cv2.morphologyEx(zhiwen_duan, cv2.MORPH_CLOSE, kernel)
cv2.imshow( 'zhiwen_new1',zhiwen_new)
cv2.waitKey(0)
##闭运算:先膨胀后腐蚀 作用:弥合较窄的间断和细长的沟壑，消除小的孔洞，填补轮廓线
wenzi = cv2.imread('wenzi.png')
cv2.imshow('wenzi',wenzi)
# cv2.waitKey(0)
kernel = np.ones((2,2),np.uint8) #设置kenenel
# 作用:突出显示图像中强度变化剧烈的地方膨胀
# cv2.waitKey(0)
pz_wenzi=cv2.dilate(wenzi,kernel,iterations=1)
cv2.imshow(  'pz_wenzi',pz_wenzi)
#腐蚀
fs_wenzi=cv2.erode(wenzi,kernel, iterations=1)
cv2.imshow( 'fs_wenzi',fs_wenzi)
# cv2.waitKey(0)
# 膨胀-腐蚀
gradient = cv2.morphologyEx(wenzi,cv2.MORPH_GRADIENT, kernel)
cv2.imshow(  'gradient',gradient)
cv2.waitKey(0)



sun = cv2.imread('../sun.png')
cv2.imshow(  'sun_yuantu',sun)
cv2.waitKey(0)
kernel = np.ones( (2,2),np.uint8)
#开运算
# 用于提取比周围区域亮的细节。
# 用于提取比周围区域暗的细节。
#设置kenenel大小
open_sun=cv2.morphologyEx(sun, cv2.MORPH_OPEN, kernel)
cv2.imshow(  'open_sun',open_sun)
# cv2.waitkey(0)
#顶帽
tophat = cv2.morphologyEx(sun,cv2.MORPH_TOPHAT, kernel)
cv2.imshow('TOPHAT',tophat)
# cv2.waitkey(0)
#闭运算
close_sun=cv2.morphologyEx(sun,cv2.MORPH_CLOSE,kernel)
cv2.imshow( 'close_sun',close_sun)
# cv2.waitKey(0)
blackhat = cv2.morphologyEx(sun,cv2.MORPH_BLACKHAT, kernel)
cv2.imshow( 'BLACKHAT',blackhat)
cv2.waitKey(0)
cv2.destroyAllWindows()