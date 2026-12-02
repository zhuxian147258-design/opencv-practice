import cv2
#读取输入图像
image = cv2.imread('Mona Lisa.png')
#显示输入图像
cv2.imshow('yuan tu',image)
cv2.waitKey(0)
'''-------------图片预处理-----------'''
(h, w) = image.shape[:2] #  获取图像尺寸
# 函数cv2.dnn.bLobFromImage:实现图像预处理，从原始图像构建一个符合人工神经网络输入格式的四维块。
#  blob = cv2.dnn. blobFromImage(image, Scalefacton-None, size=None, mean-None, sWapRB=None, crop-None)
# image:表示输入图像。
# calefactor:表示对图像内的数据进行缩放的比例因子。具体运算是每个像素值*scalefactor，该值默认为1.
# ize:用于控制blob的宽度、高度。
# nean:表示从每个通道减去的均值。 (0，0，0):表示不进行均值减法。即，不对图像的B、G、R通道进行任何减法操作。
# 若输入图像本身是B、G、R通道顺序的，并且下一个参数swapRB值为True.
# 则mean值对应的通道顺序为R、G、B。·opencv BGR RGB
# sWapRB:表示在必要时交换通道的R通道和B通道。一般情况下使用的是RGB通道。而OpenCV通常采用的是BGR通道。
# 因此可以根据需要交换第1个和第了个通道。该值默认为False。
# crop:布尔值，如果为 True，则在调整大小后进行居中裁剪。
# 返回值:blob:表示在经过缩放、裁剪、减均值后得到的符合人工神经网络输入的数据。该数据是一个四维数据。
# 布局通常使用N(表示batch size)、C(图像通道数，如RGB图像具有三个通道)、H(图像高度)、W(图像宽度)表示
blob = cv2.dnn.blobFromImage(image, 1, (w,h),(0,0,0),swapRB=False,crop=False)
'''----------加载模型-------------'''
