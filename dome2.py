import cv2
video_capture = cv2.VideoCapture(r"C:\Users\27096\Downloads\蓝紫色科幻星球8秒无缝循环动画制作.mp4")

if not video_capture.isOpened():
    print("无法打开视频")
    exit()

while True:
    ret, frame = video_capture.read()
    if not ret:
        break
    # 将图像从一种颜色空间转换为另一种颜色空间。
    # frame = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)

    cv2.imshow('Video',frame)

    if cv2.waitKey(60) == 27:
        break

video_capture.release()
cv2.destrouAllWindows()