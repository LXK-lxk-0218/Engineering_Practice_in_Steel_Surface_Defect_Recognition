# -*- coding: utf-8 -*-
# 文件：src/steel/models/__init__.py
# 作用：models = 网络结构（零件）。一种网络一个文件，各自用 @register_model 登记到花名册
#       （src/steel/models/registry.py 里的 MODEL_REGISTRY）。
#
# 目前只有注册表本身；具体网络（LeNet / VGG / ResNet …）等讲义下一版再加。
# 加进来之后记得在本文件里 import 一次——只有被 import 的模块，装饰器才会执行、才会登记。