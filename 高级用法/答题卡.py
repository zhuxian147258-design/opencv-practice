import cv2
import numpy as np
from openpyxl.styles.builtins import total

ANSWER_KEY = {0:1,1:4,2:0,3:3,4:1}

def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")

    # 计算4个点的坐标和
    # 左上角的 x+y 最小
    # 右下角的 x+y 最大
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    # 计算4个点的坐标差
    # 右上角的 x-y 最小
    # 左下角的 x-y 最大
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]

    return rect

def four_point_transform(image,pts):
# 获取输入坐标点
    rect = order_points(pts)
    (tl,tr,br,bl) = rect
    widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    maxWidth = max(int(widthA), int(widthB))
    heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    maxHeight = max(int(heightA), int(heightB))
    #变换后对应坐标位置
    dst = np.array([[0,0],[maxWidth - 1, 0],
                    [maxWidth - 1, maxHeight - 1],[0, maxHeight - 1]], dtype = "float32")
    M =cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))
    # 返回变换后结果
    return warped


def sort_contours(cnts, method="left-to-right"):
    reverse = False
    i = 0
    # 如果是从右向左或者从下向上排序
    if method == "right-to-left" or method == "bottom-to-top":
        reverse = True
    # 从左到右 / 从右到左
    if method == "top-to-bottom" or method == "bottom-to-top":
        i = 1
    boundingBoxes = [cv2.boundingRect(c) for c in cnts]

    # 将轮廓和边界框绑定起来，然后进行排序
    (cnts, boundingBoxes) = zip(*sorted(zip(cnts, boundingBoxes),key=lambda b: b[1][i],reverse=reverse))

    return cnts, boundingBoxes

def cv_show(name,img):
    cv2.imshow(name,img)
    cv2.waitKey(0)

image = cv2.imread(r"C:\Users\27096\Desktop\images\test_01.png")
contours_img = image.copy()
gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
blurred = cv2.GaussianBlur(gray,(5,5),0)
cv_show('blurred',blurred)
edged = cv2.Canny(blurred,75,200)
cv_show('edged',edged)
#轮廓检测
cnts = cv2.findContours(edged.copy(),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[-2]
cv2.drawContours(contours_img,cnts,-1,(0,0,255),3)
cv_show('contours_img',contours_img)
docCnt = None
# 银据轮廓大小进行排序，准备透视变换
cnts = sorted(cnts,key=cv2.contourArea,reverse=True)
for c in cnts:#遍历每一个轮廓
    peri = cv2.arcLength(c,True)
    approx = cv2.approxPolyDP(c,0.02*peri,True) #轮廓近似
    if len(approx) == 4:
        docCnt = approx
        break
#执行透视变换
warped_t = four_point_transform(image,docCnt.reshape(4,2))
warped_new = warped_t.copy()
cv_show('warped',warped_t)
warped = cv2.cvtColor(warped_t,cv2.COLOR_BGR2GRAY)
#阈值处理
thresh = cv2.threshold(warped,0,255,cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
cv_show('thresh',thresh)
thresh_Contours = thresh.copy()
#找到每一个圆圈轮廓
cnts = cv2.findContours(thresh,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[-2]
warped_Contours = cv2.drawContours(warped_t,cnts,-1,(0,0,255),1)
cv_show('warped_Contours',warped_Contours)

questionCnts = []
for c in cnts:#遍历轮廓并计算比例和大小
    (x,y,w,h) = cv2.boundingRect(c)
    ar = w/float(h)
    if w >= 20 and h >= 20 and 0.9<=ar <=1.1 :
        questionCnts.append(c)
print(len(questionCnts))


# 将所有选项轮廓从上到下排序
questionCnts = sort_contours(questionCnts, method="top-to-bottom")[0]
correct = 0

# 每道题5个选项
for (q,i) in enumerate(np.arange(0, len(questionCnts), 5)):
    cnts = sort_contours(questionCnts[i:i+5])[0]
    bubbled = None
    #遍历每一个结果
    for(j,cnt) in enumerate(cnts):
        # 使用mask来判断结果
        mask = np.zeros(thresh.shape,dtype = "uint8")
        cv2.drawContours(mask,[c],0,255,-1)
        cv_show('mask',mask)
        # 通过计算非零点数量来算是否选择这个答案
        # 利用掩膜(mask)进行“与操作，只保留mask位置中的内容
        thresh_mask_and = cv2.bitwise_and(thresh,mask,mask = mask)
        cv_show('thresh_mask_and',thresh_mask_and)
        total = cv2.countNonZero(thresh_mask_and)# 统计灰度值不为0的像素数
        if bubbled is None or total > bubbled[0]:#通过阈值判断，保存灰度值最大的序号
            bubbled = (total, j)

    color = (0,0,255)
    k = ANSWER_KEY[q]

    if k == bubbled[1]:
        color = (0,255,0)
        correct = correct + 1

    cv2.drawContours(warped_new,[cnts[k]],-1,color,3)
    cv_show('warpeding',warped_new)
score = (correct/5.0)*100
print("[INF0] score:{:.2f}%".format(score))
cv2.putText(warped_new,"{:.2f}%".format(score),(10,30),cv2.FONT_HERSHEY_SIMPLEX,0.9,(0,0,255),2)
cv2.imshow("Origunal",image)
cv2.imshow("Exam",warped_new)
cv2.waitKey(0)
