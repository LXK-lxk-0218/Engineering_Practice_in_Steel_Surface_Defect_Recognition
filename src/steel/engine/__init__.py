# -*- coding: utf-8 -*-
# 文件：src/steel/engine/__init__.py
# 作用：训练引擎相关：
#       env.py         选设备、固定随机种子
#       loops.py       训练一轮 / 评估 / 批量预测（课上的 engine.py，加上了分段计时）
#       checkpoint.py  模型包 best.pt 的保存与加载（训练和推理之间唯一的约定）
#       plots.py       画训练曲线
#
# 目前只有 env.py；loops.py / checkpoint.py / plots.py 等讲义下一版给出后再补。