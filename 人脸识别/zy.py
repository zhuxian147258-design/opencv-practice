'''
作业：
将摄像头实时画面分割成四个方格，每个方格应用不同的艺术风格滤镜，最后拼接成一个完整画面展示出来。
提示：图像缩放一下再处理，不然会卡顿
横向拼接：np.hstack((img1,img2))
纵向拼接：np.vstack((img1,img2))
'''

import cv2
import numpy as np


def apply_artistic_filter(frame, filter_type):
    """应用不同的艺术风格滤镜"""

    if filter_type == 'pencil':  # 铅笔画效果
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        inv = 255 - gray
        blur = cv2.GaussianBlur(inv, (21, 21), 0)
        pencil = cv2.divide(gray, 255 - blur, scale=256)
        return cv2.cvtColor(pencil, cv2.COLOR_GRAY2BGR)

    elif filter_type == 'oil':  # 油画效果
        return cv2.xphoto.oilPainting(frame, 7, 1)

    elif filter_type == 'sketch':  # 素描效果
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        sketch = cv2.bitwise_not(gray)
        blur = cv2.GaussianBlur(sketch, (15, 15), 0)
        sketch = cv2.divide(gray, 255 - blur, scale=256)
        return cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)

    elif filter_type == 'cartoon':  # 卡通效果
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.medianBlur(gray, 5)
        edges = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                      cv2.THRESH_BINARY, 9, 9)
        color = cv2.bilateralFilter(frame, 9, 300, 300)
        cartoon = cv2.bitwise_and(color, color, mask=edges)
        return cartoon

    elif filter_type == 'vintage':  # 复古效果
        sepia = np.array([[0.272, 0.534, 0.131],
                          [0.349, 0.686, 0.168],
                          [0.393, 0.769, 0.189]])
        vintage = cv2.transform(frame, sepia)
        return np.clip(vintage, 0, 255).astype(np.uint8)

    elif filter_type == 'mosaic':  # 马赛克效果
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (w // 10, h // 10), interpolation=cv2.INTER_LINEAR)
        mosaic = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
        return mosaic

    elif filter_type == 'thermal':  # 热成像效果
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        thermal = cv2.applyColorMap(gray, cv2.COLORMAP_JET)
        return thermal

    elif filter_type == 'negative':  # 底片效果
        return 255 - frame

    else:  # 原图
        return frame


def process_frame(frame, scale=0.5):
    """处理帧：分割、应用滤镜、拼接"""

    # 缩放图像以提高性能
    h, w = frame.shape[:2]
    new_w = int(w * scale)
    new_h = int(h * scale)
    frame = cv2.resize(frame, (new_w, new_h))

    # 获取四个象限
    h, w = frame.shape[:2]
    half_h = h // 2
    half_w = w // 2

    # 分割成四个部分
    top_left = frame[0:half_h, 0:half_w]
    top_right = frame[0:half_h, half_w:w]
    bottom_left = frame[half_h:h, 0:half_w]
    bottom_right = frame[half_h:h, half_w:w]

    # 应用不同的滤镜
    # 可以在这里修改滤镜类型
    filters = ['pencil', 'oil', 'sketch', 'cartoon']
    # 或者使用热成像、马赛克等效果
    # filters = ['thermal', 'mosaic', 'vintage', 'negative']

    top_left_filtered = apply_artistic_filter(top_left, filters[0])
    top_right_filtered = apply_artistic_filter(top_right, filters[1])
    bottom_left_filtered = apply_artistic_filter(bottom_left, filters[2])
    bottom_right_filtered = apply_artistic_filter(bottom_right, filters[3])

    # 横向拼接
    top_row = np.hstack((top_left_filtered, top_right_filtered))
    bottom_row = np.hstack((bottom_left_filtered, bottom_right_filtered))

    # 纵向拼接
    result = np.vstack((top_row, bottom_row))

    # 添加文字标签
    font = cv2.FONT_HERSHEY_SIMPLEX
    labels = ['Pencil', 'Oil', 'Sketch', 'Cartoon']
    positions = [(10, 30), (half_w + 10, 30), (10, half_h + 30), (half_w + 10, half_h + 30)]

    for i, (label, pos) in enumerate(zip(labels, positions)):
        cv2.putText(result, label, pos, font, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(result, label, pos, font, 0.7, (0, 0, 0), 1, cv2.LINE_AA)

    # 添加分割线
    cv2.line(result, (half_w, 0), (half_w, h), (255, 255, 255), 2)
    cv2.line(result, (0, half_h), (w, half_h), (255, 255, 255), 2)

    return result


def main():
    # 打开摄像头
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("无法打开摄像头")
        return

    print("按 'q' 键退出")
    print("按 'r' 键随机切换滤镜组合")
    print("按 'f' 键切换缩放比例 (0.3/0.5/0.7)")

    # 可用的滤镜列表
    filter_list = ['pencil', 'oil', 'sketch', 'cartoon',
                   'vintage', 'mosaic', 'thermal', 'negative', 'original']

    current_filters = ['pencil', 'oil', 'sketch', 'cartoon']
    scale = 0.5

    while True:
        ret, frame = cap.read()
        if not ret:
            print("无法获取帧")
            break

        # 处理帧
        result = process_frame(frame, scale)

        # 显示结果
        cv2.imshow('Artistic Filters - 4 Quadrants', result)

        # 键盘控制
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):  # 随机切换滤镜
            import random
            current_filters = random.sample(filter_list, 4)
            print(f"当前滤镜组合: {current_filters}")
        elif key == ord('f'):  # 切换缩放
            if scale == 0.3:
                scale = 0.5
            elif scale == 0.5:
                scale = 0.7
            else:
                scale = 0.3
            print(f"缩放比例: {scale}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()