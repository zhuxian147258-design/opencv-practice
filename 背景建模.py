import cv2
#视频
cap = cv2.VideoCapture('test.avi')
# getStructuringELement(shape，ksize，anchor=None)得到一个卷积核。主婴用于后续的腐蚀、膨胀、开、闭等运算。
# 参数:shape:设定卷积核的形状，可选如下三个参数:
#           1:MORPH_RECT(矩形卷积核
#           2:MORPH_CROSS(十字形卷积核)
#           3:MORPH_ELLIPSE(椭圆形卷积核)
#       ksize:设定卷积核的大小、
#       anchor:表示描点的位置，一般c=1，表示描点位于中心
kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
#创建混合高斯模型，用于背景建模
fgbg = cv2.createBackgroundSubtractorMOG2()
while True:
    ret, frame = cap.read() #ret:Ture表示正常读取到的图像，frame：从视频中获取当前一帧图片
    if not ret:
        break
    cv2.imshow('frame', frame)
    fgmask = fgbg.apply(frame)
    cv2.imshow('fgmask', fgmask)
    fgmask_new = cv2.morphologyEx(fgmask, cv2.MORPH_OPEN, kernel)
    cv2.imshow('fgmask_new', fgmask_new)
    #寻找视频中的轮廓
    contours = cv2.findContours(fgmask_new, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    for c in contours:
        #计算各轮廓的周长
        perimeter = cv2.arcLength(c, True)
        if perimeter < 188:
            #找到一个直矩阵
            x, y, w, h = cv2.boundingRect(c)
            #画出这个矩阵
            fgmask_new_rect = cv2.rectangle(fgmask, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.imshow('fgmask_new_rect', fgmask_new_rect)
    k = cv2.waitKey(60)
    if k == 27:
        break
cap.release()
cv2.destroyAllWindows()