""""
作业：
给定一个图片：‘hua.png’，要求在同一窗口内完成以下操作：
chapters、用红色画出花的外部轮廓
2、用绿色画出其近似轮廓（ε设置为轮廓周长的0.005）
"""
import cv2
phone = cv2.imread('hua.png')
phone_gray = cv2.cvtColor(phone, cv2.COLOR_BGR2GRAY)
# cv2.imshow('phone2', phone_gray)
cv2.waitKey(0)
ret, phone_binary = cv2.threshold(phone_gray,  240,255,cv2.THRESH_BINARY)#阂值处理为二值
cv2.imshow( 'phone_binary',phone_binary)
# cv2.waitKey(0)
contours, hierarchy = cv2. findContours (phone_binary, cv2.RETR_TREE, cv2. CHAIN_APPROX_SIMPLE)
contours = cv2.findContours(phone_binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)[-2] # 通用
# print(hierarchy)
print(len(contours))
image_copy = phone.copy()
cv2.drawContours (image=image_copy, contours=contours, contourIdx=1, color=(0, 0,255),thickness=2)
cv2.imshow('Contours_show', image_copy)
cv2.waitKey(0)

phone = cv2.imread('hua.png')
phone_gray = cv2.cvtColor(phone,cv2.COLOR_BGR2GRAY) #转换为灰度图
ret, phone_thresh = cv2. threshold (phone_gray, 240,255, cv2. THRESH_BINARY) #二值化
# cv2.imshow( 'phone_thresh',phone_thresh)
# image, contours, hierarchy = V2.findContours(phone_thresh, CV2.RETR_TREE, CV2.CHAIN APPROX NONE)#获取轮廓
contours=cv2. findContours (phone_thresh, cv2.RETR_TREE, cv2. CHAIN_APPROX_NONE)[ -2]
epsilon = 0.005 * cv2.arcLength(contours[0],  True)#设置近似精度
approx = cv2.approxPolyDP(contours[1], epsilon, True)#对轮廓进行近似
print(contours[0].shape)
print(approx.shape)
phone_new = phone.copy()
image_contours = cv2.drawContours (phone_new, [approx], contourIdx=-1, color=(0,255,0),thickness=5)#i
# cv2.imshow( 'phone',phone)
# cv2.waitKey(0)
cv2.imshow( 'image_contours',image_contours)
cv2.waitKey(0)