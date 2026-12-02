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
# cv2.waitKey(0)


boxFilter_1 = cv2.boxFilter(noise, -1,  (3,3),normalize = True) # 2, 方框滤波
cv2.imshow(  'boxFilter_1',boxFilter_1)
# cv2.waitKey(0)
boxFilter_2 = cv2.boxFilter(noise,-1,  (3,3),normalize = False)

cv2.imshow(   'boxFilter_2',boxFilter_2)
# cv2.waitKey(0)
# # # cv2.GaussianBlur(src, ksize[, sigmaX[, sigmaY[, dst]]])高斯滤波
###参数说明:
###src:输入图像，通常是一个NumPy数组。

##ksize:滤波器的大小，它是一个元组，表示在水平和垂直方向上的像素数量。例如，(5，5)表示一个5x5的滤波器。
###sigmoX和sigmaY:分别表示在X轴和Y轴方向上的标准差。这些值与滤波器大小相同。默认情况下，它们都等于0，这意味着没有高斯模糊。
### dst:输出图像，通常是一个NumPy数组。如果为None，则会创建一个新的数组来存储结果。

GaussianB = cv2.GaussianBlur (noise,  (3,3), 1) #标准差为1,标准正太分布.3、高斯滤波
cv2.imshow(  'GaussianBlur',GaussianB)
# cv2.waitKey(0)
# cv2.medianBlur(src,ksize[,dst])中值滤波

# src:输入图像。
#ksize:滤波器的大小，它是一个整数，表示在水平和垂直方向上的像素数量。例如，5表示一个5x5的滤波器。
# dst:输出图像，通常是一个NumPy数组。如果为None，则会创建一个新的数组来存储结果。

medianB = cv2.medianBlur(noise,   3)
cv2.imshow(   'medianBlur',medianB)
cv2.waitKey(0)
cv2.destroyAllWindows()
#4、中值滤波