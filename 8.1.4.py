import cv2
import numpy as np

def add_peppersalt_noise(image, n=10000):
    result = image.copy()
    h, w = image.shape[:2]#获取图片的高和宽
    for i in range(n): #生成n个椒盐噪声
        x = np.random.randint(  0, h)
        y = np.random.randint( 0, w)
        if np.random.randint( 0, 2) == 0:
            result[x,y] = 0
        else:
            result[x,y] = 255
    return result
##
image = cv2.imread('3.png')
cv2.imshow( 'yntu',image)
# cv2.waitKey(0)
noise = add_peppersalt_noise(image)
cv2.imshow( 'noise',noise)
# cv2.waitkey(0)
##chapters、均值滤波 bur
blur_1 = cv2.blur(noise,  (3,3))
#卷积核为3，3效果一般，清晰度一般
cv2.imshow( 'blur_1',blur_1)
# cv2.waitKey(0)
blur_2 = cv2.blur(noise,  (63,63))
cv2.imshow( 'blur_2',blur_2)
cv2.waitKey(0)