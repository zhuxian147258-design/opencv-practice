import os
import cv2

"""======================计算两个指纹间匹配点的个数================"""

def getNum(src,model):
    img1 = cv2.imread(src)
    img2 = cv2.imread(model)
    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(img1,None)
    kp2, des2 = sift.detectAndCompute(img2,None)
    flann =cv2.FlannBasedMatcher()
    matches = flann.knnMatch(des1,des2,k=2)
    ok= []
    for m,n in matches:
        if m.distance < 0.8*n.distance:
            ok.append(m)
    num = len(ok)
    return num
"""========================获取指纹编号========================="""
def getID(src,database):
    max = 0
    for file in os.listdir(database):
        model = os.path.join(database,file)
        num = getNum(src,model)
        print("文件名:",file,"匹配点个数:",num)
        if num > max:
            max = num
            name = file
    ID = name[0]
    if max < 200:
        id =9999
    return ID
"""===========================根据指纹编号，获取对应姓名================"""
def getName(ID):
    nameID = {0:'张三',1:'李四',2:'王五',3:'赵六',4:'朱老七',5:'钱八',6:'曹九',7:'王二麻子',8:'andy',9:'Anna',9999:"没找到"}
    name = nameID.get(int(ID))
    return name
"""=========================主函数======================"""
if __name__ == "__main__":
    src = "src.BMP"
    database = "database"
    ID = getID(src,database)
    name = getName(ID)
    print("识别结果为:",name)

