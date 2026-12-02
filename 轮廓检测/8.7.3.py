import cv2
phone = cv2.imread('phone.png')
phone_gray = cv2.cvtColor(phone,cv2.COLOR_BGR2GRAY) #转换为灰度图
ret, phone_thresh = cv2. threshold (phone_gray, 120,255, cv2. THRESH_BINARY) #二值化
# image, contours, hierarchy = V2.findContours(phone_thresh, CV2.RETR_TREE, CV2.CHAIN APPROX NONE)#获取轮廓
contours=cv2. findContours (phone_thresh, cv2.RETR_TREE, cv2. CHAIN_APPROX_NONE)[ -2]
epsilon = 0.01 * cv2.arcLength(contours[0],  True)#设置近似精度
approx = cv2.approxPolyDP(contours[0], epsilon, True)#对轮廓进行近似
print(contours[0].shape)
print(approx.shape)
phone_new = phone.copy()
image_contours = cv2.drawContours (phone_new, [approx], contourIdx=-1, color=(211,250,144),thickness=5)#i
cv2.imshow( 'phone',phone)
# cv2.waitKey(0)
cv2.imshow( 'image_contours',image_contours)
cv2.waitKey(0)