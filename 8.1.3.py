import cv2
image = cv2.imread( '3.png',0) #灰度图,
ret, binary = cv2.threshold(image,175,255, cv2.THRESH_BINARY)
ret1, binaryinv = cv2.threshold(image,175,255, cv2.THRESH_BINARY_INV)
ret2 , trunc = cv2.threshold(image,175,255, cv2.THRESH_TRUNC)
ret3, tozero = cv2.threshold(image,175,255, cv2.THRESH_TOZERO)
ret4, tozeroinv = cv2.threshold(image,175,255, cv2.THRESH_TOZERO_INV)

cv2.imshow( 'gray', image)
# cv2.waitKey(0)
cv2.imshow( 'binary', binary)
# cv2.waitKey(0)
cv2.imshow( 'trunc', trunc)
# cv2.waitKey(0)
cv2.imshow( 'tozero', tozero)
# cv2.waitKey(0)
cv2.imshow(  'tozeroinv', tozeroinv)
cv2.waitKey(0)
