import cv2
import numpy as np

# 提前训练的人脸照片
images=[]
images.append(cv2.imread( 'hg1.png', cv2.IMREAD_GRAYSCALE))
images.append(cv2.imread(  'hg2.png', cv2.IMREAD_GRAYSCALE))
images.append(cv2.imread( 'pyy1.png', cv2.IMREAD_GRAYSCALE))
images.append(cv2.imread(  'pyy2.png', cv2.IMREAD_GRAYSCALE))

labels=[0,0,1,1]
dic={0:'hg',1:'pyy',-1:'无法识别'}

predict_image=cv2.imread( 'hg.png', cv2.IMREAD_GRAYSCALE) # 待识别人脸

# cv2.face.LBPHFaceRecognizer_create(radius=None, neighbors=None, grid_x=None, grid_y=None, threshold=None)
# 功能：创建一个LBPH的人脸特征识别器
# radius: 可选参数 圆形局部二进制模式的半径，建议使用默认值
# neighbors: 可选参数，圆形局部二进制模式的采样点数，建议使用默认值
# grid_x: 可选参数 水平方向上的的单元格数，默认值为8，即将LBP特征图在水平方向上划分为8个单元。
# grid_y: 可选参数 垂直方向上的的单元格数，默认值为8，建议使用默认值，若grid_x和grid_y都为默认值
# 则表示特征图划分为8*8大小，统计8*8大小的直方图。
# threshold: 可选参数 人脸识别时使用的阈值，建议使用默认值
recognizer=cv2.face.LBPHFaceRecognizer_create(threshold=80)

# 函数train用给定的数据和相关标签训练生成的实例模型。该函数的语法格式为
# None = 识别器对象.train( src, labels )
# 其中，各参数的含义如下：
# src: 训练图像，用来学习的人脸图像
# labels: 标签，人脸图像对应的标签。
recognizer.train(images,np.array(labels))

# 函数predict()对一个待识别人脸图像进行判断，寻找与当前图像距离最近的人脸图像。
# 与哪幅人脸图像距离最近，就将当前待测图像标注为该人脸图像对应的标签。
# 若待识别人脸图像与所有人脸图像的距离都大于特定的距离值(阈值)，则认为没有找到对应的结果。
# 参数与返回值含义如下：
# src: 需要识别的图像
# label: 返回的识别结果标签，返回-1表示无法识别当前人脸。
# confidence: 返回的置信度评分，用来衡量识别结果与原有模型之间的距离。
# 评分越小表示匹配越高，但是若高于80，则认为识别结果与原有模型差距大。
label,confidence=recognizer.predict(predict_image)

print('这是：',dic[label])
print('置信度：',confidence)