# -*- coding: utf-8 -*-
# 文件：prepare_data.py（项目根目录，入口脚本）
# 作用：扫描、校验、划分 NEU-CLS，结果写到 data/processed/。整个项目只需要跑一次。
#
# 用法：
#   .\scripts\py.cmd prepare_data.py              # 默认随机种子 42
#   .\scripts\py.cmd prepare_data.py --seed 0     # 换一种划分（注意：换了以后，之前训练的模型就不能和新的比了）
#
# 入口脚本只做三件事：读命令行参数 → start_run（起名字、建目录、装日志）→ 调用包里的函数。
# 真正干活的代码都在 src/steel/ 包里。

# 导入命令行参数解析模块
import argparse

# 从自定义模块导入原始数据集路径常量
from steel.common.paths import NEU_RAW_DIR
# 从自定义模块导入保存 json 文件的工具函数
from steel.common.recorder import save_json
# 从自定义模块导入运行目录、日志初始化工具
from steel.common.run_dir import start_run
# 从数据处理模块导入数据准备主函数
from steel.data.prepare import prepare


def main() -> None:
    # 创建命令行参数解析器，添加脚本描述
    parser = argparse.ArgumentParser(description="清洗并划分 NEU-CLS")
    # 增加 --seed 参数，整数类型，默认值 42，提示文字说明用途
    parser.add_argument("--seed", type=int, default=42, help="划分用的随机种子")
    # 解析命令行传入的参数，存入 args 对象
    args = parser.parse_args()

    # 启动一次运行：创建运行目录、获取运行对象和日志器
    run, logger = start_run("prepare")
    try:
        # 调用数据准备函数，传入原始数据路径和随机种子，拿到统计结果
        stats = prepare(NEU_RAW_DIR, seed=args.seed)
        # 在本次运行目录下保存 prepare_report.json，记录数据统计信息
        save_json(run.file("prepare_report.json"), stats)
        logger.info("数据准备完成")
    except Exception:
        logger.exception("数据准备失败")
        raise


if __name__ == '__main__':
    main()