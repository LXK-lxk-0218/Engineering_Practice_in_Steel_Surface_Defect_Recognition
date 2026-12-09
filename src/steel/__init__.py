# -*- coding: utf-8 -*-
# 文件：src/steel/__init__.py
# 作用：把 steel 文件夹标记成一个 Python 包（package）。
#       有了这个文件，别的代码才能写 from steel.common.paths import ROOT 这样的“绝对导入”。
#       它就是 uv init 建的 src/steel_defect/__init__.py（后来改名为 steel）。
__version__ = "1.0.0"