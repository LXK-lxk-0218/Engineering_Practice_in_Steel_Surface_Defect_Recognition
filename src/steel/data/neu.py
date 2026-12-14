# -*- coding: utf-8 -*-
# 文件：src/steel/data/neu.py
# 作用：NEU-CLS 的类别表。全项目只在这里写一次——
#       划分、训练、评估、预测、画图都从这里读，绝不在别的文件里再抄一份。
#       （抄两份，迟早有一份改了另一份没改，标签就全乱了。）
#
# 列表的顺序就是类别编号：Cr=0, In=1, Pa=2, PS=3, RS=4, Sc=5。顺序一旦定下就不要改。

# 文件名前缀，例如 Cr_1.bmp
CLASSES: list[str] = ["Cr", "In", "Pa", "PS", "RS", "Sc"]

# 中文名，写报告、打日志用
CLASS_ZH: dict[str, str] = {
    "Cr": "龟裂",
    "In": "夹杂",
    "Pa": "斑块",
    "PS": "麻点",
    "RS": "压入氧化皮",
    "Sc": "划痕",
}

NUM_CLASSES: int = len(CLASSES)

# NEU-CLS 每张图都是 200×200 的灰度图
IMAGE_SIZE: int = 200