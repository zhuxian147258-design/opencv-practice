import cv2
import numpy as np


a = cv2.imread(r"1.png")
a_new = cv2.resize(a,(500,500))
# a_new = cv2.resize(a,None,fx=0.5,fy=0.5)
a = a_new
cv2.imshow('a',a)
# cv2.imshow('a_new',a_new)
# cv2.waitKey(0)
cv2.destroyAllWindows()


############################chapters############################
# a = cv2.imread(r"chapters.png")

a[250:500,250:400] = a[0:250,100:250]
# cv2.imshow('b',b)
cv2.imshow('a',a)
cv2.waitKey(0)
cv2.destroyAllWindows()
# print(a.shape)

############################2############################
a = cv2.imread(r"1.png")
xxx=np.random.randint(0,256,(3,3))
print(xxx)
a[40:140,540:605] = np.random.randint(0,256,(100,65,3))
cv2.imshow('masaike',a)
cv2.waitKey(0)
cv2.destroyAllWindows()

############################3############################
b = cv2.imread('1.png',cv2.IMREAD_GRAYSCALE)
# print(b)
cv2.imshow('xx',b)
a=cv2.waitKey(0)
cv2.destroyAllWindows()
cv2.imwrite('2.png',b)
cv2.imshow('chapters。png',a)

