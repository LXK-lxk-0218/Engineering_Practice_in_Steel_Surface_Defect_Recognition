# -*- coding: utf-8 -*-
# 文件：src/steel/data/__init__.py
# 作用：数据相关的代码都放在 src/steel/data/ 下：
#       neu.py      类别表（唯一一份）
#       prepare.py  扫描 → 校验 → 划分 → 统计，结果写到 data/processed/
#       dataset.py  Dataset、数据增强、DataLoader（课上讲过的内容，这里只是换了个家）