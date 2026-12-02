import cv2
import numpy as np
import sys
def cv_show(name,img):
    cv2.imshow(name,img)
    cv2.waitKey(0)

def detectAndDescribe(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)#将彩色图片转换成灰度图
    sift = cv2.SIFT_create() #建立SIFT生成器
    # 检测SIFT特征点，并计算描述符，第二个参数为掩膜
    (kps,des) = sift.detectAndCompute(gray,None)
    #将结果转换成numpy数组
    kps_float = np.float32([kp.pt for kp in kps])
    # kp.pt 包含两个值，分别是关键点在图像中的x和y坐标。这些坐标通常是浮点数，可以精确地描述关键点在图像中的位置。
    return (kps,kps_float,des)

''''读取拼接图片'''
imageA = cv2.imread('A.jpg')
cv_show('imageA',imageA)
imageB = cv2.imread('B.jpg')
cv_show('imageB',imageB)
'''计算图片特征点及描述符'''
(kpsA,kps_floatA,desA) = detectAndDescribe(imageA)
(kpsB,kps_floatB,desB) = detectAndDescribe(imageB)
'''建立暴力匹配器BFMatcher，在匹配大型训练集合时使用FlannBasedMatcher速度更快。'''
matcher = cv2.BFMatcher()
rawMatches = matcher.knnMatch(desB,desA,2)
good = []
matches = []
for m in rawMatches:
    # 当最近距离跟次近距离的比值小于0.65值时，保留此匹配对/
    if len(m) == 2 and m[0].distance <0.65*m[1].distance:
        good.append(m)
        # 存储两个点在featuresA，featuresB中的索引值
        matches.append((m[0].queryIdx,m[0].trainIdx))
print(len(good))
print(matches)
# drawatcheskin (ingl, keupaints, ing2, keupaints2, mctchesito2, outimg, matchcolon-lone, singlePaint colon-lone, matchestask-Mone, fags-lone)LE4
# 参数:img1:第一张原始图像。
# keypoints1:第一张原始图像的关键点。
#img2:第二张原始图像。
# keypoints2:第二张原始图像的关键
# matches1to2:从第一个图像到第二个图像的匹配，这意味着keypints1[i]在keypoints2[Matches[i]中有一个对应的点。
# outImg:绘制结果图像。
# matchColor:匹配连线与关键点点的颜色，当matchColor == Scalar::all(-1)时，代表取随机颜色
#singlePointColor:没有匹配项的关键点的颜色，当singlePointColor == Scalar::all(-1)时，代表取随机颜色.
#matchesMask:确定绘制哪些匹配项的掩码。如果掩码为空，则绘制所有匹配项。
#fags:绘图功能的一些标志。具体有:
# CV.DRAW_MATCHES_FLAGS_DEFAULT
# CV.DRAW_ MATCHES_FLAGS _DRAWL RICH KEYPOINTS
# CV.DRAW_ MATCHES_FLAGS_DRAW OVER_OUTIMG
# CV. DRAW_ MATCHES_FLAGS_ NOT _DRAW_ SINGLE POINTS
vis = cv2.drawMatchesKnn(imageB,kpsB,imageA,kpsA,good,None,flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
cv_show('Keypoint Matches',vis)

'''透视变换'''
if len(matches)>4:#当筛选后的匹配对大于4时，计算视角变换矩阵。
    # 获取匹配对的点坐标
    ptsB = np.float32([kps_floatB[i] for (i,_) in matches])   #matches是通过阂值筛选之后的特征点对象
    ptsA = np.float32([kps_floatA[i] for (_,i) in matches])    #kps_floatA是图片A中的全部特征点坐标
# 计算透视变换矩阵
#  findHomography(srcPoints, dstPoints, method-None, ransacReprojThreshold-None, mask-lone, maxIters-None, confidence-None)
# 计算视角变换矩阵，透视变换函数，与cv2.getPerspectiveTransform()的区别在与可多个数据点变换
#参数srcPoints:图片A的匹配点坐标
# 参数dstPoints:图片B的匹配点坐标
# 参数method:计算变换矩阵的方法。
# 0- 使用所有的点，最小二乘
# RANSAC- 基于随机样本一致性，见https://zhuanlan.zhihu.com/p/402727549
# LMEDS- 最小中值
# RHO-基于渐近样
#ransacReprojThreshold:最大允许重投影错误阀值，该参数只有在method参数为RANSAC与RHO的时启用，默认为3
# 返回值:中H为变换矩阵，mQSk是掩模标志，指示哪些点对是内点，哪些是外点。内点:指那些与估计的模型非常接近的数据点，通常是正确匹配或真实数据。外点:指那些与估计的模型不一致的数据点，通常是噪声、错误匹配或其他异常值。
    (H,mask) = cv2.findHomography(ptsB,ptsA,cv2.RANSAC,10)
else:
    print('图片未找到4个以上的匹配点')
    sys.exit()

result = cv2.warpPerspective(imageB,H,(imageB.shape[1] + imageA.shape[1],imageB.shape[0]))
cv_show('resultB',result)
#将图片A传入result图片最左端
result[0:imageA.shape[0],0:imageA.shape[1]]=imageA
cv_show('result',result)
cv2.imwrite('pinjie.jpg',result)