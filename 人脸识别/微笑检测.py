import cv2
faceCascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
smile = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')
cap = cv2.VideoCapture(r"C:\Users\27096\Desktop\xiao.mp4")  # 初始化摄像头
while True:  # 处理每一帧
    ret, image = cap.read()  # 读取一帧
    image = cv2.flip(image, 1)  # 图片翻转，水平翻转（镜像）
    # 没有读到，直接退出
    if ret is None:
        break
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)  # 灰度化（彩色BGR-->灰度Gray）

    faces = faceCascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=15, minSize=(5, 5))  # 人脸检测
    # --->处理每个人脸<---
    for (x, y, w, h) in faces:
        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
        # 提取人脸所在区域，单通道形式
        roi_gray_face = gray[y:y + h, x:x + w]
        cv2.imshow( "lian", roi_gray_face)
        # 微笑检测，仅在人脸区域内检测
        smiles = smile.detectMultiScale(roi_gray_face, scaleFactor=1.5, minNeighbors=10, minSize=(50, 50))
        for (sx, sy, sw, sh) in smiles:
            # 绘制微笑区域
            a = x + sx
            b = y + sy
            cv2.rectangle(image, (a, b),(a + sw, b + sh), (255, 0, 0), 2)
            # 显示文字"smile"表示微笑了
            cv2.putText(image, "smile", (x, y), cv2.FONT_HERSHEY_COMPLEX_SMALL, 1,
                        (0, 255, 255), thickness=2)

    # 显示结果
    cv2.imshow( "detect", image)
    key = cv2.waitKey(25)
    if key == 27:
        break
cap.release()
cv2.destroyAllWindows()