# iiwa 视觉抓取实验

图漾 FM811-E2 固定在桌外，KUKA iiwa 从上方抓取随机摆放的单个木块。仓库从离线回放开始，待实验室确定相机 SDK、夹爪型号和机器人接口后接入实机。

## 第一次运行

在仓库根目录使用 Python 3.10 或更新版本。以下示例只需 Python 标准库。

```sh
python -m grasp.vision examples/depth_pair.json
python -m grasp.calibration --demo
python -m unittest discover -s tests
```

第一条读取合成的空桌和木块深度图，预期找到 6 个前景像素，中心为 (2.0, 1.5) 像素。第二条计算两个合成验证点的空间误差，预期分别为 0 和 5 mm。两项示例可用于检查开发环境。

## 团队分工与下一步

| 模块 | 当前入口 | 建议首项任务 |
| --- | --- | --- |
| 相机采集 | `examples/depth_pair.json` | 导出成对深度帧、内参和时间戳，记录深度比例 |
| 手外标定 | `grasp/calibration.py` | 从标定板和机器人位姿求相机到基座矩阵，用独立检查点验证 |
| 木块定位 | `grasp/vision.py` | 加入连通域和顶面矩形，用同一批留出摆位对比空桌差分与桌面高度法 |
| 抓取执行 | `docs/interfaces.md` | 按约定实现候选位姿和离线状态机，记录每次摆位及重试 |

## 参与开发

选一个模块开 Issue，写清输入样例、预期输出和验收方法。从 `main` 新建功能分支，完成测试后提 Pull Request，并在描述中附复现命令和输出。实机数据记录采集条件，合成数据标明来源。
