智慧飞行无人机道路病害检测数据集 -无人机航拍道路损伤检测数据集，![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/79268bcbacd44ec99aa126d36bcc8ee5.png)
1014张，![提供](https://i-blog.csdnimg.cn/direct/37c5602300864b38bc9a9118eac31830.png)
yolo，voc，coco三种标注方式
图像尺寸:640*640
类别数量:7类
训练集图像数量:822; 验证集图像数量:101； 测试集图像数量:91![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/9e621002e52f4413a846a70d9c7115b3.png)

类别名称: 每一类图像数 ，每一类标注数
rutting 车辙 | 24,33
longitudinal crack 纵向裂缝 | 208,260
tambalan 路面拥包 | 472,637
edge crack 边缘裂缝 | 106,111
pothole 坑槽 / 坑洞 | 313,728
alligator crack 龟裂 / 网状裂缝 | 159,225
bumps and sags 路面凹凸 | 13,13
image num: 1014


# 无人机航拍道路损伤检测数据集
## 数据集详情表
|项目|参数|
| ---- | ---- |
|数据集名称|无人机航拍道路损伤检测数据集|
|总图像数量|1014张|
|图像尺寸|640*640|
|标注格式|YOLO、VOC、COCO|
|类别总数|7类|
|训练集|822张|
|验证集|101张|
|测试集|91张|

### 类别统计
|类别英文|类别中文|含该类图像数|标注总数|
| ---- | ---- | ---- | ---- |
|rutting|车辙|24|33|
|longitudinal crack|纵向裂缝|208|260|
|tambalan|路面拥包|472|637|
|edge crack|边缘裂缝|106|111|
|pothole|坑槽/坑洞|313|728|
|alligator crack|龟裂/网状裂缝|159|225|
|bumps and sags|路面凹凸|13|13|

## yolo配置文件 road_damage.yaml
```yaml
nc: 7
names:
  0: rutting
  1: longitudinal crack
  2: tambalan
  3: edge crack
  4: pothole
  5: alligator crack
  6: bumps and sags
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/8bde44a146ea4263b0be99add9968ae4.png)

## 关键词
道路病害检测、无人机道路巡检、路面坑槽裂缝识别、公路损伤检测、航拍路面缺陷、YOLO目标检测、市政道路自动化排查![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/d1c4d788037a4e59bcfbde5bed488b34.png)


## 应用场景
1. 无人机公路、市政道路航拍巡检，自动识别路面各类病害
2. 公路养护部门道路病害普查，统计坑槽、裂缝、拥包位置
3. 科研方向：航拍视角路面缺陷识别算法研究
4. 无人机巡检配套AI系统，病害定位导出报表

## YOLOv11简易训练代码
```python
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO("yolo11n.pt")
    train_results = model.train(
        data="road_damage.yaml",
        epochs=50,
        imgsz=640,
        batch=8,
        device=0,
        workers=2,
        conf=0.25
    )
    #模型评估
    metrics = model.val()
    #推理测试
    result = model.predict("road_test.jpg",save=True)
```

## 推理代码
```python
from ultralytics import YOLO

model = YOLO("runs/detect/train/weights/best.pt")

def road_damage_infer(img_path):
    out_list = []
    res = model.predict(img_path,conf=0.3)
    for r in res:
        for box in r.boxes:
            cls_idx = int(box.cls)
            conf = float(box.conf)
            box_xyxy = box.xyxy.tolist()[0]
            out_list.append({
                "class_name":model.names[cls_idx],
                "confidence":round(conf,2),
                "box":box_xyxy
            })
    return out_list
```

配套PyQt可视化界面完整代码。可做。
