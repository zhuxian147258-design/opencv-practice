import cv2
phone=cv2.imread('phone.png')#读取原图
phone_gray=cv2.cvtColor(phone,cv2.COLOR_BGR2GRAY)#灰度图的处理
ret, phone_binary = cv2. threshold (phone_gray, 120,255, cv2. THRESH_BINARY)#二值化
contours= cv2.findContours (phone_binary, cv2.RETR_TREE, cv2. CHAIN_APPROX_SIMPLE)[-2]
area_0 = cv2.contourArea(contours[0])#轮廓面积
print(area_0)
area_1 = cv2.contourArea(contours[2])
print(area_1)
# arcLength(InputArray curve, bool closed)
# 轮廓周长
# curve，输入的二维点集(轮廓顶点)，可以是 vector 或Mat 类型。
# closed，用于指示曲线是否封闭
length = cv2.arcLength(contours[0],closed=True)
print(length)
# 根据面积显示特定轮廓
a_list=[]
for i in contours:
    if cv2.contourArea(i)>10000:
        a_list.append(i)
image_copy = phone.copy()
image_copy = cv2.drawContours(image=image_copy, contours=a_list, contourIdx=-1, color=(0,255,0), thickness=3)
cv2.imshow('Contours_show_10000',image_copy)
cv2.waitKey(0)
# 1轮廓定位好方法
#  根据轮廓面积进行排序'
sortcnt = sorted(contours, key=cv2.contourArea,reverse=True)[0] #选取最大面积的轮廓
image_contours =  cv2.drawContours(image_copy, [sortcnt],contourIdx=-1,color=(0,0,255),thickness=3)#r
cv2.imshow( 'image_contours',image_contours)
# cv2.waitKey(0)
####外接圆、外接矩形，..
# 1外接圆、外接矩形’
cnt = contours[6]
(x,y),r=cv2.minEnclosingCircle(cnt)#计算轮廓的外接圆
phone_circle = cv2.circle(phone, (int(x),int(y)),int(r),(0,255,0),2)#绘制外接圆的方法
cv2.imshow('phone_circle',phone_circle)
# cv2.waitKey(0)
x,y,w,h=cv2.boundingRect(cnt)#计算轮廓的最小外接矩形
phone_rectangle = cv2.rectangle (phone, (x,y), (x+w,y+h), (0,255,0), 2)
#在图像上绘制矩形
cv2.imshow( 'phone_rectangle',phone_rectangle)
cv2.waitKey(0)