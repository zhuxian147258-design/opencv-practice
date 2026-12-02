import cv2
import numpy as np
def cv_show(name, img):
    cv2.imshow(name, img)
    cv2.waitKey(0)

def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    #按照顺序找到对应坐标0123，分别是  左上，右上，右下，左下
    s = pts.sum(axis=1)         #对pts矩阵的每一行进行求和操作
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

def four_point_transform(image, pts):
    rect = order_points(pts)#输入坐标点
    (tl, tr, br, bl) = rect
    #计算输入的w和h
    widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    maxWidth = max(widthA, widthB)
    heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    maxHeight = max(heightA, heightB)#变换后对应坐标位置
    dst = np.array([[0,0],[maxWidth - 1, 0],
                    [maxWidth - 1, maxHeight - 1],[0, maxHeight - 1]], dtype = "float32")
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (int(maxWidth), int(maxHeight)))
    return warped
def resize(image, width=None, height=None, inter=cv2.INTER_AREA):
    dim = None
    (h, w) = image.shape[:2]
    if width is None and height is None:
        return image
    if width is None:
        ratio = height / float(h)
        dim = (int(w * ratio), height)
    else:
        ratio = width / float(w)
        dim = (width, int(h * ratio))
    resized = cv2.resize(image,dim,interpolation=inter)
    return resized






image = cv2.imread('fapiao.jpg')
cv2.imshow('image', image)

#图片过大，进行缩小处理
ratio = image.shape[0] / 500.0
orig = image.copy()
image = resize(orig, height=500)
cv_show('1', image)

#轮廓检测
print("STEP 1:轮廓检测")
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

edged = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
cnts = cv2.findContours(edged.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)[-2]
image_contours = cv2.drawContours(image.copy(), cnts, -1, (0, 255, 0), 3)
cv_show('image_contour', image_contours)

print("STEP 2:获取最大轮廓")
screenCnt = sorted(cnts, key=cv2.contourArea, reverse=True)[0]
print(screenCnt.shape)
peri = cv2.arcLength(screenCnt, True)
screenCnt = cv2.approxPolyDP(screenCnt, 0.05 * peri, True)
print(screenCnt.shape)
image_contour = cv2.drawContours(image.copy(), [screenCnt], -1, (0, 255, 0), 2)

cv2.imshow('image_contours', image_contour)
cv2.waitKey(0)

#############
#透视变换
warped = four_point_transform(image, screenCnt.reshape(4, 2)*ratio)
cv2.imshow('invoice_new', warped)
cv2.namedWindow('xx', cv2.WINDOW_NORMAL)
cv2.imshow('XX', warped)
cv2.waitKey(0)
#二值处理
warped = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
ref = cv2.threshold(warped, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
cv_show('ref', ref)
ref=resize(ref, width=900)
kernel = np.ones((2,2), np.uint8)
ref_new = cv2.erode(ref,kernel,iterations = 1)

rotated_image = cv2.rotate(ref_new, cv2.ROTATE_90_CLOCKWISE)
cv2.imshow("result", rotated_image)
cv2.waitKey(0)
