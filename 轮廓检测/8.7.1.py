import cv2
phone = cv2.imread('phone.png')
phone_gray = cv2.cvtColor(phone, cv2.COLOR_BGR2GRAY)
# cv2.imshow('phone2', phone_gray)
# cv2.waitKey(0)
ret, phone_binary = cv2.threshold(phone_gray,  120,255,cv2.THRESH_BINARY)#阂值处理为二值
# cv2.imshow( 'phone_binary',phone_binary)
# cv2.waitKey(0)
contours, hierarchy = cv2. findContours (phone_binary, cv2.RETR_TREE, cv2. CHAIN_APPROX_SIMPLE)
# contours = cv2.findContours(phone_binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)[-2] # 通用
# print(hierarchy)
print(len(contours))
image_copy = phone.copy()
cv2.drawContours (image=image_copy, contours=contours, contourIdx=-1, color=(0,255, 0),thickness=2)
cv2.imshow('Contours_show', image_copy)
cv2.waitKey(0)