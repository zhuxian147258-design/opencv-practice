import cv2
import numpy as np
def cv_show(name, img):
    cv2.imshow(name, img)
    cv2.waitKey(1)

def order_points(pts):
    # 创建一个 4×2 的数组，用来存放排序后的四个点
    rect = np.zeros((4, 2), dtype="float32")

    # 左上角点：x + y 最小
    # 右下角点：x + y 最大
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    # 右上角点：x - y 最大
    # 左下角点：x - y 最小
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]

    return rect


def four_point_transform(image, pts):
    # 对四个点进行排序
    rect = order_points(pts)
    (tl, tr, br, bl) = rect

    # 计算左右两条边的长度，取较大的作为新图像宽度
    widthA = np.sqrt(
        ((br[0] - bl[0]) ** 2) +
        ((br[1] - bl[1]) ** 2)
    )

    widthB = np.sqrt(
        ((tr[0] - tl[0]) ** 2) +
        ((tr[1] - tl[1]) ** 2)
    )

    maxWidth = max(int(widthA), int(widthB))

    # 计算上下两条边的长度，取较大的作为新图像高度
    heightA = np.sqrt(
        ((tr[0] - br[0]) ** 2) +
        ((tr[1] - br[1]) ** 2)
    )

    heightB = np.sqrt(
        ((tl[0] - bl[0]) ** 2) +
        ((tl[1] - bl[1]) ** 2)
    )

    maxHeight = max(int(heightA), int(heightB))

    # 目标图像的四个角点
    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]
    ], dtype="float32")

    # 计算透视变换矩阵
    M = cv2.getPerspectiveTransform(rect, dst)

    # 进行透视变换
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))

    return warped

cap = cv2.VideoCapture(0)# 确保摄像头是可以启动的状态。
if not cap.isOpened():
    print("Cannot open camera")
    exit()

while True:
    flag =0 #用于标识 当前是否检测到文档
    ret,image = cap.read() #如果正确读取帧，ret为True
    orig = image.copy()#读取失败，则退出循环
    if not ret:
        print('不能读取摄像头')
        break
    cv_show('image',image)
    gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    #预处理
    gray = cv2.GaussianBlur(gray,(5,5),0)# 高斯滤波
    edged = cv2.Canny(gray, 50, 150)
    cv_show('1',edged)

    #轮廓检测
    cnts = cv2.findContours(edged,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[-2]
    cnts = sorted(cnts, key = cv2.contourArea,reverse = True)
    image_contours = cv2.drawContours(image,cnts,-1,(0,255,0),2)
    cv_show('image_contours',image_contours)
    #遍历轮廓
    for c in cnts:
        #计算轮廓近似
        peri = cv2.arcLength(c,True) #计算轮廓的周长
        # C表示输入的点集
        # epsion表示从原始轮廓到近似轮廓的最大距离，它是一个准确度参数
        # True表示封闭的
        approx = cv2.approxPolyDP(c,0.02*peri,True)#轮廓近似
        area = cv2.contourArea(approx)
        #4个点的时候就拿出来
        if area > 10000 and len(approx) == 4:
            screenCnt = approx
            flag = 1
            print(peri,area)
            print('检测到文档')
            break
    if flag == 1:
        # 展示结果
        # print("STEP2:获取轮廓")
        image_contours = cv2.drawContours(image,[screenCnt],0,(0,255,0),2)
        cv_show('image',image_contours)
        #透视变换
        warper = four_point_transform(orig,screenCnt.reshape(4,2))
        cv_show('warper',warper)
        #二值处理
        warped = cv2.cvtColor(warper,cv2.COLOR_BGR2GRAY)
        ref = cv2.threshold(warped,135,255,cv2.THRESH_BINARY)[1]
        # ref = cv2.threshold (warped, 0, 255, cv2. THRESH_BINARY | cv2. THRESH_0TSU)[1]
        cv_show('ref',ref)
cap.release()
cv2.destroyAllWindows()