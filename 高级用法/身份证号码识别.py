import cv2
# 绘图展示
def cv_show(name, image):
    cv2.imshow(name, image)
    cv2.waitKey(0)

def sort_contours(cnts, method='left-to-right'):
    reverse = False
    i = 0
    if method == "right-to-left" or method == 'bottom-to-top':
        reverse = True
    if method == 'top-to-bottom' or method == 'bottom-to-top':
        i = 1
    boundingBoxes = [cv2.boundingRect(c) for c in cnts]
    (cnts, boundingBoxes) = zip(*sorted(zip(cnts, boundingBoxes),
                                        key=lambda b: b[1][i],
                                        reverse=reverse))
    return cnts, boundingBoxes

'''模板图像中的数字定位处理'''
img = cv2.imread("sfz_tp.png")
cv_show('img', img)
gray = cv2.imread("sfz_tp.png", 0)
ref = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)[1]
cv_show('ref', ref)

# 计算轮廓: cv2.findContours()数接受的参数为二值图，即黑白的(不是灰度图)
# CV2.RETR_EXTERNAL 只检测外轮廓，CV2.CHAIN APPROX SIMPLE只保留终点坐标
refCnts, hierarchy = cv2.findContours(ref, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
cv2.drawContours(img, refCnts, -1, (0, 255, 0), 2)
cv_show('img', img)

refCnts = sort_contours(refCnts, method='left-to-right')[0]
# 保在模板中每个数字对应的像素值
digits = []
for (i, c) in enumerate(refCnts):
    (x, y, w, h) = cv2.boundingRect(c)
    roi = ref[y - 2:y + h + 2, x - 2:x + w + 2]
    roi = cv2.resize(roi, (57, 88))
    # roi = cv2.bitwise_not(roi)  #按位取反操作。将图像的每个像素值反转 11111111（255）<->00000000(0)
    cv_show('roi',roi)
    digits.append(roi)
cv2.destroyAllWindows()

'''身份证号识别'''
img = cv2.imread('sfz.jpg')
imgg=img.copy()
cv_show('img', img)
gray = cv2.imread('sfz.jpg', 0)
cv_show('gray', gray)
ref = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY_INV)[1]
cv_show('ref', ref)
# 计算轮廓: cv2.findContours()数接受的参数为二值图，即黑白的(不是灰度图)
# CV2.RETR_EXTERNAL 只检测外轮廓，CV2.CHAIN APPROX SIMPLE只保留终点坐标
refCnts = cv2.findContours(ref.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
a=cv2.drawContours(img.copy(), refCnts, -1, (0, 255, 0), 2)
cv_show('img', a)
# cv2.destroyAllWindows()
# 遍历轮廓，找到数字部分像素区城
locs = []
for c in refCnts:
    (x, y, w, h) = cv2.boundingRect(c)  # 计外接知形
    # 选择合适的区域，根据实际任务来
    if (330<y<360) and x > 220:  # 符的留下来
        locs.append((x, y, w, h))

locs = sorted(locs, key=lambda x: x[0])
import numpy as np
output = []
for (gX, gY, gW, gH) in locs:
    group = gray[gY - 2:gY + gH + 2, gX - 2:gX + gW + 2]  # 适当加一点边界cv_show('group',group)
    # 预处理
    group = cv2.threshold(group, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    cv_show('group',group)

    roi = cv2.resize(group, (57, 88))
    cv_show('roi',roi)
    '''-------使用模板匹配，计算匹配得分-----------'''
    scores = []
    # 在模板中计算每一个得分
    for digitROI in digits:
        # 模板匹配
        result = cv2.matchTemplate(roi, digitROI, cv2.TM_CCOEFF)
        (_, score, _, _) = cv2.minMaxLoc(result)
        scores.append(score)
    # 得到最合适的数字
    jieguo=str(np.argmax(scores))
    output.append(jieguo)

    cv2.rectangle(imgg, (gX - 5, gY - 5), (gX + gW + 5, gY + gH + 5), (0, 0, 255), 1)
    cv2.putText(imgg, jieguo, (gX, gY - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
# 打印结果
print("Card ID #: {}".format("".join(output)))
cv2.imshow("Image", imgg)
cv2.waitKey(0)
cv2.destroyAllWindows()



































