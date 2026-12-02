import cv2
import numpy as np
#图片打码

a = cv2.imread(r"C:\Users\27096\Downloads\star.png")
xxx=np.random.randint(0,256,(3,3))
print(xxx)
a[100:200,200:300] = np.random.randint(0,256,(100,100,3))
cv2.imshow('masaike',a)
cv2.waitKey(0)
cv2.destroyAllWindows()

a = cv2.imread(r"C:\Users\27096\Downloads\star.png")
b = cv2.imread(r"C:\Users\27096\Downloads\shiyan.png")
b[200:350,200:350] = a[50:200,100:250]
cv2.imshow('b',b)
cv2.imshow('a',a)
cv2.waitKey(0)
cv2.destroyAllWindows()

a = cv2.imread(r"C:\Users\27096\Downloads\star.png")
a_new = cv2.resize(a,(10,100))
a_new = cv2.resize(a,None,fx=0.5,fy=0.5)
cv2.imshow('a',a)
cv2.imshow('a_new',a_new)
cv2.waitKey(0)
cv2.destroyAllWindows()