import numpy as np
import cv2

from 机器学习.dame3 import feature_names

# 打开视频
cap = cv2.VideoCapture('test.avi')
#   随机生成颜色，用于绘制轨迹
color = np.random.randint(0, 255, (100, 3))
#   读取视频第一帧
ret, old_frame = cap.read()
#   将第一帧转换为灰度图像
old_gray = cv2.cvtColor(old_frame, cv2.COLOR_BGR2GRAY)
#   定义特征点检测参数
feature_params = dict( maxCorners = 100, #最大角点数量
                       qualityLevel = 0.3,  #角点质量的阈值
                       minDistance = 7)     #最小距离，用于分散角点
# 使用角点检测方法找到特征点
# godeaturesTo Track (inge, maxcomers, qualityLeveL, minDistance, corners-lone, mask None, blocksize-None, usetarispetector-None, k-lone
#   image:输入单通道图像，用灰度图
#   maxCorners:设定最大的角点个数，是最有可能的角点数，如果这个参数不大于0，那么表示没有角点数的限制。
#   qualityLevel:图像角点的最小可接受参数，质量测量值乘以这个参数就是最小特征值，小于这个数的会被抛弃。
#   minDistance:角点之间最小的欧式距离。
#   mask:检测区域。如果图像不是空的，它指定检测角的区域。
#   返回所有角点坐标位置:corners
p0 = cv2.goodFeaturesToTrack(old_gray, mask=None, **feature_params)

#   创造一个与当前帧大小相同的全零掩模，用于绘制轨迹
mask = np.zeros_like(old_frame)
#   定义Lucas-Kanade光流参数
lk_params = dict(winSize=(15,15),  # 廖口大小
                  maxLevel = 2)     #金字塔层数
#   主循环，处理视频的每一帧
while True:
    # 读取下一帧
    ret, frame = cap.read()
    # 检查是否成功读取到帧
    if not ret:
        break
    # 将当前帧转换为灰度图像
    frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # 计算光流，获取新的特征点位置和状态
    # caloOpticalFLowPyrLK(prevImg, nextImg, prevPts, nextPts, status=None, ern=None, winsize-None, maxLevel=None
    # criteria = None, flags = None, minEigThreshold = None)
    # prevImg: 前一帧图像
    # nextImg: 当前帧图像
    # prevPts: 前一帧图像中特征点坐标
    # nextPts: 当前帧图像中特征点坐标，可以为None
    # winSize: 搜索窗口的大小
    # maxLevel: 金字塔层数
    # criteria: 停止迭代的准则
    # 返回值:
    # nextPts:在当前帧中估计出的特征点坐标
    # status:一个与prevPts一样大小的状态向量，用于表示特征点是否被成功跟踪到。
    # err:一个prevPts样大小的误差向量，用于表示估计误差
    p1, st, err = cv2.calcOpticalFlowPyrLK(old_gray, frame_gray,p0, None, **lk_params)
    # 选择好的点(状态为1的点)
    good_new = p1[st == 1]
    good_old = p0[st == 1]
    #绘制轨迹
    for i, (new, old) in enumerate(zip(good_new, good_old)):
        a, b = new  #获取新点的坐标或者[a，b]=new
        c, d = old  # 获取旧点的坐标
        a, b, c, d = int(a), int(b), int(c), int(d) #转换为整数
        # 在掩模上绘制线段，连接新点和旧点
        mask = cv2.line(mask, (a, b), (c, d),color[i].tolist(), 2)
        cv2.imshow('mask', mask)
    # 将掩模添加到当前帧上，生成最终图像
    img = cv2.add(frame, mask)
    # 显示结果图像
    cv2.imshow('frame', img)
    # 等待150ms，检测是否按下了Esc键(键码为27)
    k = cv2.waitKey(150)
    if k == 27: #按下Esc键，退出循环
        break
    # 更新旧灰度图和旧特征点
    old_gray = frame_gray.copy()
    p0 = good_new.reshape(-1, 1, 2) # 重新整理特征点为适合下次计算的形状 (38,2)-->(38,1,2)
# 样放资源
cap.release()
cv2.destroyAllWindows()