import cv2
tracker = cv2.TrackerCSRT_create()# 创建一个CSRT跟踪器实例
tracking = False# 跟踪标志，默认为False
cap = cv2.VideoCapture(0)# 打开默认摄像头(通常编号为0)
while True:
    ret, frame = cap.read()#从摄像头读取一帧图像
    frame=cv2.flip(frame, 1)#镜像翻转
    # 如果没有正确读取到图像，则退出循环
    if not ret:
        break
    # 检查是否有按键被按下，如果是's'键，则设置跟踪标志为True，并选择R0I
    if cv2.waitKey(1) == ord('s'):
        tracking = True
    # 让用户在当前帧中选择一个矩形区域作为要跟踪的对象
        roi = cv2.selectROI('Tracking', frame, showCrosshair=False)
    #是否显示十字准星
    # 初始化跟踪器，传入当前帧和选定的R0I

        tracker.init(frame, roi)
    # 如果跟踪标志为True，则更新跟踪器
    if tracking:
        success, box = tracker.update(frame)
    #如果跟踪成功，获取对象的位置
        if success:
            x,y,w,h=[int(v) for v in box]#确保所有坐标都是整数
            # 在frame上绘制矩形框以显示跟踪结果
            cv2.rectangle(frame,  (x, y),  (x + w, y + h), (0, 255, 0),  2)
            # 显示处理后的帧

    cv2.imshow( 'Tracking',frame)
    #检查是否按下了ESC键(ASCII码27)，如果按下则退出循环
    if cv2.waitKey(1) == 27:
        break
    #释放摄像头资源
cap.release()
# 关闭所有penCV创建的窗口
cv2.destroyAllWindows()