# 保存最终识别结果
output = []

# 遍历每一组数字
for (gX, gY, gW, gH) in locs:
    groupOutput = []

    # 截取当前数字组，适当增加边界
    group = gray[gY - 5:gY + gH + 5, gX - 5:gX + gW + 5]
    cv_show("group", group)

    # 二值化
    group = cv2.threshold(
        group,
        0,
        255,
        cv2.THRESH_BINARY | cv2.THRESH_OTSU
    )[1]
    cv_show("group", group)

    # 查找当前组中每个数字的轮廓
    digitCnts = cv2.findContours(
        group.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )[-2]

    # 从左到右排序
    digitCnts = myutils.sort_contours(
        digitCnts,
        method="left-to-right"
    )[0]

    # 遍历当前组中的每一个数字
    for c in digitCnts:

        # 获取外接矩形
        (x, y, w, h) = cv2.boundingRect(c)

        # 提取ROI
        roi = group[y:y + h, x:x + w]
        roi = cv2.resize(roi, (57, 88))
        cv_show("roi", roi)

        # 模板匹配
        scores = []

        # 与0~9模板分别匹配
        for (digit, digitROI) in digits.items():

            result = cv2.matchTemplate(
                roi,
                digitROI,
                cv2.TM_CCOEFF
            )

            (_, score, _, _) = cv2.minMaxLoc(result)
            scores.append(score)

        # 得分最高的数字
        groupOutput.append(str(np.argmax(scores)))

    # 在图片上画框
    cv2.rectangle(
        image,
        (gX - 5, gY - 5),
        (gX + gW + 5, gY + gH + 5),
        (0, 0, 255),
        1
    )

    # 显示识别结果
    cv2.putText(
        image,
        "".join(groupOutput),
        (gX, gY - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 0, 255),
        2
    )

    # 保存结果
    output.extend(groupOutput)

# 输出最终识别结果
print("Credit Card Type: {}".format(FIRST_NUMBER[output[0]]))
print("Credit Card #: {}".format("".join(output)))

# 显示最终结果
cv2.imshow("Image", image)
cv2.waitKey(0)
cv2.destroyAllWindows()