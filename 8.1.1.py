import cv2
a = cv2.imread('4.png')
b = cv2.imread('timg98.jpg')
c = a+10
#图片
cv2.imshow('yuan',a)
cv2.imshow('a+10',c)
cv2.waitKey(0)


c = a[50:450,50:400]+b[50:450,50:400]
cv2.imshow( 'a+b',c)
cv2.waitKey(0)
#对于cv2.add()运算，当对图像a，图像b进行加法求和时，遵循以下规则:
#当某位置像素相加得到的数值小于255时，该位置数值为两图像该位置像素相加之和
#当某位置像素相加得到的数值大于255时，该位置数值为255
a = cv2.imread('4.png')
b = cv2.imread('timg98.jpg')
b = cv2.resize(b, (400,400))

a = cv2.resize(a,(400,400))
c = cv2.add(a,b)
#也可以使用使用
cv2.imshow( 'a add b',c)
cv2.waitKey(0)
cv2.destroyAllWindows()
#图像加权运算
#就是在计算两幅图像的像素值之和时，将每幅图像的权重考虑进来，可以用公式表示为dst=src1xa+Src2xB+V
c =cv2.addWeighted(a,0.5,b,  0.5,  10)
#10:图像的亮度值(常数)，将添加到加权和上
cv2.imshow( 'addWeighted',c)
cv2.waitKey(0)
cv2.destroyAllWindows()