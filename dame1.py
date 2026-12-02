import cv2

a = cv2.imread('1.png')

cv2.imshow('tu',a)
b = cv2.waitKey(0)
print(b)
cv2.destroyAllWindows()
img_new = cv2.resize(a, None, fx=0.5, fy=0.5)
cv2.imshow('img_new',img_new)
cv2.waitKey(0)
cv2.destroyAllWindows()
#
# b = cv2.imread('chapters.png',cv2.IMREAD_GRAYSCALE)
# # print(b)
# cv2.imshow('xx',b)
# a=cv2.waitKey(0)
# cv2.destroyAllWindows()
#
# cv2.imwrite('2.png',b)
#
# a= cv2.imread(r'da9ed01e441f42c008deb042d048345c.png')
# b = a[30:230,100:300]
# cv2.imshow('yuantu',a)
# cv2.imshow('qiepian',b)
# cv2.waitKey(0)
# cv2.destroAllWindows()