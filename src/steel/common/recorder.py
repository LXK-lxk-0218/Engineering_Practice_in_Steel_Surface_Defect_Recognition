# -*- coding: utf-8 -*-
# 文件：src/steel/common/recorder.py
# 作用：把数字落到文件里。日志是给人看的，csv / json 是给程序（画图、对比）读的。
#
#   CSVRecorder  每次 append 一行（一个字典），文件不存在时自动先写表头。
#                训练时每个 epoch 一行指标，预测时每帧一行结果，都用它。
#   save_json / load_json  一次运行的“总结”（最好的准确率、总耗时……）存成 json。
#
# 为什么每轮都立刻写盘，而不是最后一起写？
#   训练到第 80 轮断电 / 报错 / 按了 Ctrl+C，前 79 轮的记录还在。

import csv
import json
from pathlib import Path
from typing import Any


class CSVRecorder:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fields: list[str] | None = None          # 表头（第一行写入时确定）

    def append(self, row: dict[str, Any]) -> None:
        """追加一行。第一次调用时用这一行的键作为表头。"""
        new_file = not self.path.exists()            # 文件还不存在 → 这是第一行，要先写表头
        if self._fields is None:
            self._fields = list(row.keys())          # 表头 = 第一行字典的键，顺序也照它
        # newline=""：防止 Windows 上每行之间多出一个空行
        # utf-8-sig：带 BOM 的 utf-8，用 Excel 直接双击打开中文也不乱码
        # "a" = append，追加模式：写在文件末尾，不覆盖前面的行
        with self.path.open("a", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self._fields)   # 按表头的列顺序写字典
            if new_file:
                writer.writeheader()
            writer.writerow(row)
        # 离开 with，文件就关闭了：这一行已经实实在在写进硬盘

    def extend(self, rows: list[dict[str, Any]]) -> None:
        """一次追加多行（就是循环调用 append）。"""
        for row in rows:
            self.append(row)


def save_json(path: Path, data: Any) -> Path:
    """把字典、列表等存成 json 文件，返回文件路径。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)   # 上级文件夹不存在就先建好
    # ensure_ascii=False：中文原样保存；indent=2：缩进排版，人也能读；
    # default=str：遇到 Path 等对象转成字符串
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str),
                    encoding="utf-8")
    return path


def load_json(path: Path) -> Any:
    """读 json 文件，返回字典或列表。"""
    return json.loads(Path(path).read_text(encoding="utf-8"))


if __name__ == "__main__":
    # 自检：在项目根目录执行  .\scripts\py.cmd -m steel.common.recorder
    from steel.common.paths import RUNS_DIR

    demo = RUNS_DIR / "_selftest"
    (demo / "demo.csv").unlink(missing_ok=True)        # 先删掉上次自检留下的，避免越跑越长
    rec = CSVRecorder(demo / "demo.csv")
    rec.append({"epoch": 1, "loss": 0.9, "acc": 0.61})
    rec.append({"epoch": 2, "loss": 0.5, "acc": 0.83})
    save_json(demo / "summary.json", {"best_acc": 0.83, "模型": "演示"})
    print((demo / "demo.csv").read_text(encoding="utf-8-sig"))
    print(load_json(demo / "summary.json"))