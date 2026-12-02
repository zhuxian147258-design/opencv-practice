import cv2
img = cv2.imread("3.png")
# 转灰度
gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
# Sobel X方向
sobel_x = cv2.Sobel(gray,cv2.CV_64F,1,0,ksize=3)
# Sobel Y方向
sobel_y = cv2.Sobel(gray,cv2.CV_64F,0,1,ksize=3)
sobel = cv2.magnitude(sobel_x,sobel_y)
sobel = cv2.convertScaleAbs(sobel)
cv2.imshow("Sobel",sobel)
cv2.imshow("sobel_x",sobel_x)
cv2.imshow("sobel_y",sobel_y)
cv2.waitKey(0)
cv2.destroyAllWindows()
# import cv2
# img = cv2.imread("3.png")
# cv2.imshow("img",img)
# gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
# # 降噪
# blur = cv2.GaussianBlur(gray,(5,5),0)
# # Canny边缘检测
# edge = cv2.Canny(blur,50,150)
# cv2.imshow("Canny",edge)
# cv2.waitKey(0)
# cv2.destroyAllWindows()