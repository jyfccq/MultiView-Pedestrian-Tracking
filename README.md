# 多视角行人检测与跟踪

URP 项目的 Python / PyQt5 桌面应用。支持本地视频检测、按编号回放轨迹，以及用标定相机将多个视角中的行人投影到同一张地面图上。

| 入口 | 可以做什么 | 需要准备 |
| --- | --- | --- |
| 独立视频 | YOLO11s 行人检测、运动跟踪、编号搜索、轨迹导出、人流统计 | 自己的视频和 YOLO11s 权重 |
| 多视角工作台 | 同步回放、标注、检测评估、地面定位与跨帧跟踪 | 数据集、相机标定、检测结果和地面融合文件 |
| MultiviewX 双模型协同 | 对短缺口做 YOLO11s 与 YOLO26s 复核，查看补点证据和对照指标 | 六路检测框、地面图、ReID 模型及评估输入 |

## 从自己的视频开始

以下命令在仓库根目录的 Windows PowerShell 中运行。建议单独创建虚拟环境。运行视频检测前，将自行取得的 `yolo11s.pt` 放在仓库根目录，与 `yolo_detect.py` 同级。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-video.txt
.\.venv\Scripts\python.exe multiview-v2/video_only.py
```

选择本地视频，打开行人跟踪，检测完成后搜索编号或导出轨迹。输出保存在本机的 `视频检测结果/`。没有安装 ReID 模型时，独立入口默认使用运动跟踪。需要外观匹配时参考 [ReID 配置](multiview-v2/resources/reid/README.md)。

视频和摄像头模式显示图像平面轨迹。地面坐标、跨相机融合和双模型协同使用有标定的离线序列。

## 多视角实验

先检查 `multiview-v2/datasets.yaml` 中的数据路径。相对路径以配置文件所在目录为基准。默认布局把 URP2 放在本仓库的父目录下，与本仓库并列。完整主窗口还需要配置对应数据集和本地资源。准备好后运行 `python multiview-v2/main.py`。

在 MultiviewX 选择 **地面占据图 → ReID 重识别 → 协同评估**，可以在「多视角校验」和「双模型协同」之间切换。末 80 帧开发复测中，漏检点从 402 降到 380，断轨从 123 降到 103，误检及两类换号次数持平。数据来自同一条已用于开发的序列。[对照实验与复测条件](docs/EXPERIMENTS.md)

## 不带数据集跑测试

使用已安装基础依赖的 Python 运行。单元测试不需要原始视频、显卡、检测器或模型权重。

```powershell
python -m pip install -r multiview-v2/requirements.txt
Set-Location multiview-v2
python -B -m unittest discover -s tests
```

发布时用已有 Windows Python 3.13 环境验证了 179 项测试，并用四帧合成视频做了 CPU 检测、运动跟踪流程和文件导出检查。全新环境安装与物理摄像头性能仍需单独验证。

## 项目结构

- `multiview-v2/app/` 包含界面、相机几何、检测评估、地面融合、跟踪和统计。
- `multiview-v2/ground_*.py` 包含特征提取、融合头训练、对照评估与演示脚本。
- `multiview-v2/tests/` 包含单元测试与回归测试。
- `yolo_detect.py` 和 `YOLO26s检测评估_20261227/run_yolo26s.py` 分别生成两款检测器的离线结果。
- [维护与更新](docs/UPDATING.md) 说明如何从独立开发目录同步代码。

## 来源与使用范围

原项目说明记载，标注界面基于旧版 `labelImg_summer.py` 重构。检测使用 Ultralytics 模型，外观提取使用 Intel Open Model Zoo 模型，实验使用 MultiviewX 和 Wildtrack。保留各自来源与许可。此私有仓库用于项目协作与版本记录，未声明整套项目的开源许可。

仓库不含数据集、模型权重、本机运行库、私人影像、标注、个人轨迹或缓存。首次克隆得到的是源码与便携配置。
