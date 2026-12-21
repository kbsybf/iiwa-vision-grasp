# Fast-RUA

本目录（仓库根目录下的独立文件夹 `Fast-RUA/`）是 [roboterax/Fast-RUA](https://github.com/roboterax/Fast-RUA) 的完整源码快照，供后续借鉴/适配到本项目（`iiwa-vision-grasp`）使用。

| 项 | 值 |
| --- | --- |
| 上游仓库 | https://github.com/roboterax/Fast-RUA |
| 快照 commit | `76cde4285fe89b47512dc12028fde914704b1dfa`（2026-12-20，Merge pull request #14） |
| 复制日期 | 2026-12-21 |
| 文件数 | 2099（不含 `.git`） |
| 许可证 | Apache License 2.0，见 `Fast-RUA/LICENSE` 与 `Fast-RUA/NOTICE`（相对仓库根目录） |

说明：

- 除本来源说明外目录内容未做修改，仅移除了上游 `.git` 元数据，避免被本仓库当成嵌套 Git 仓库；上游自带 `README.md` 位于 `Fast-RUA/README.md`。
- 当前仅作为参考资料与后续优化/适配来源，**尚未接入**本项目的 `pipeline.py` 主链路，也**未安装**其依赖（`pyproject.toml` 中的依赖与本项目 `.venv` 独立，勿直接混装）。
- 后续若只取部分模块，请保留对应版权与 `NOTICE` 声明，并在日报/提交中记录上游 commit。
- 更新快照：重新克隆上游仓库到临时目录，记录新 commit 后覆盖 `Fast-RUA/`（保留本说明并更新上表）。
