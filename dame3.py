import cv2
#chapters、读取图像
a = cv2.imread(r'timg98.jpg')
#2、提取颜色通道
a1 = a[:,:,0]
a2 = a[:,:,1]
a3 = a[:,:,2]

b,g,r = cv2.split(a)
#b 包含蓝色通道
#g包含绿色通道
#r 包含红色通道
cv2.imshow('b',b)
cv2.imshow('g',g)
cv2.imshow('r',r)
#4.设置窗口显示时间，单位为毫秒(这里设置为100秒，可以根据需要调整)
cv2.waitKey(0)

cv2.destroyAllWindows()
img = cv2.merge((a1,a2,a3))
cv2.imshow('result3',img)
cv2.waitKey(0)
cv2.destroyAllWindows()