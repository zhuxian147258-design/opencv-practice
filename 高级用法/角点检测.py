"""---------角点检测-------------"""
import cv2
import numpy as np
#角点指图像中局部区域与周围区域有较大灰度变化的点或像素。
#格式：
    #cornerHarris(img, blockSize, ksize, k[, dst[, borderType]]) -> dst
#       img:输入图像。
#       blockSize:角点检测中要考虑的领域大小。
#       ksize:Sobel求导中使用的窗口大小。
#       k:Harris角点检测方程中的自由参数，取值参数为[0.04,0.06]。
#       dst:返回numpy.ndarray对象，大小和src相同，值越大，对应像素点是角的概率越高

img = cv2.imread("huanghelou.png")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
dst = cv2.cornerHarris(gray,4,3,0.04)
#标记检测到的角点
img[dst>0.05*dst.max()] = [0,0,255]
#这里通过对角点响应进行阈值处理，标记出检测到的角点。
#0.01*dst.max()是一个阈值，大于这个值的像素点会被标记为红色。
cv2.imshow("img",img)
cv2.waitKey(0)

"""--------------特征提取sift-----------------"""
#检测图像中的关键点
#cv2.SIFT_create() #cv2.xfeatures2d.SIFT_create()#创建一个sift特征的提取对象
## sift.detect(img)在图像中查找关键点
man = cv2.imread('man.png')
man_gray = cv2.cvtColor(man,cv2.COLOR_BGR2GRAY)#
sift = cv2.SIFT_create() #sift对象
kp = sift.detect(man_gray)
#kp.pt:关键点的(x，y)
# 坐标。
#kp.size:关键点的大小(尺度)。
#kp.angle:关键点的方向。
#kp.response:关键点的响应值。
#kp.0ctave:关键点所在的金字塔层级。 
#查找关键点
# drawKeypoints(image, keypoints, outImage, color=None, flags=None)
#image:原始图片
#Keypoints:从原图中获得的关键点，这也是画图时所用到的数据
# outputimage:输出图像，可以是原始图片，也可以是None
#color:颜色设置，通过修改(b,g,r)的值，更改画笔的颜色，b=蓝色，g=绿色，r=红色。
#fLags:绘图功能的标识设置
man_sift = cv2.drawKeypoints(man, kp, None,flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
cv2.imshow("man_sift",man_sift)
cv2.waitKey(0)

#使用sift.compute()计算关键点描述符，方便后期的特征匹配
kp,des = sift.compute(man,kp)
print(np.array(kp).shape,des.shape)
#输出关键点的形状和描述符的形状。
#np.array(kp).shape 表示关键点的数量和属性。
#des.shape 表示描述符的数量和属性。

















