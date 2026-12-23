# 基础题 · 手部 3D 姿态估计

Windows 11 / Python 3.12。双击 start.bat 启动。第一次在新电脑运行时需要联网安装依赖和下载 Google Hand Landmarker 模型。项目目录已配置好虚拟环境，摄像头图像只在本地内存中处理。关闭占用摄像头的会议软件后再启动。

左侧画面镜像显示，右侧为三维关节在旋转视角下的投影，自动缩放用于展示。A、D 手动旋转，R 切换自动旋转，Q 或 Esc 退出。换摄像头可在终端执行 `start.bat --source 1`，也可传视频路径。

## 演示步骤

单手完整入镜，正对摄像头，在稳定的正面光线下依次握拳（Rock）、伸食指中指（Scissors）、张开手掌（Paper）、拇指食指捏圈且其余三指伸直（OK）。每种保持约两秒。将手向侧面缓慢倾斜观察深度变化。Other 表示无法匹配四类规则，No hand 表示未检测到手。demo.mp4 用四个识别成功的静态样本展示旋转骨架，不是实时摄像头录像。

## 方法

使用预训练的 [Google 手部模型](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task)，未自行训练。输入单目 RGB，使用图像归一化坐标绘制二维骨架，使用三维世界坐标绘制旋转骨架。对四根手指计算近端与远端方向夹角和指尖相对腕部的伸展程度。以腕部至中指掌指关节的长度归一化拇指、食指间距。视频模式对最近五帧做多数表决，丢失目标后清空历史。

## 小样本实验

在本目录执行以下 PowerShell 命令。数据已存在时跳过第一行。

```powershell
.\.venv\Scripts\python.exe samples.py
.\.venv\Scripts\python.exe evaluate.py
.\.venv\Scripts\python.exe preview.py
```

- [HaGRID 抽样包](https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p) 按压缩包目录顺序取 ok、fist、peace、palm 各 25 张。以图片所属文件夹为预期类别，单手单帧测试。漏检和 Other 计错。OK 12/25，石头 21/25，剪刀 21/25，布 22/25。合计 76/100，高于总体 60% 的要求，OK 单类仍低于 60%。没有测试所有背景、多人或连续视频表现。
- [FreiHAND 官方评估标注](https://lmb.informatik.uni-freiburg.de/resources/datasets/FreihandDataset.en.html) 配合[评估图像镜像](https://huggingface.co/datasets/nalbikyungmoon/FreiHAND_pub_v2_evaluation) 编号 0 至 39。40 张检测到 39 张。各自减去腕关节坐标，再计算 21 个对应关节欧氏距离的均值，单位从米转为毫米。腕部相对 MPJPE 为 44.67 mm，未达到小于 12 mm 的要求。另作诊断，用真值拟合相似变换后 PA-MPJPE 为 16.32 mm，不能替代原指标。未检测到的图片不纳入距离均值。这不是全部 3960 张的成绩。
- 详细混淆计数见 metrics.json。复测时保持 data 目录仅含目标样本。真实相机已测试单帧采集、模型调用与画面合成，未测长时间运行。

改进方向是针对 FreiHAND 的三维监督训练和相机尺度标定。需用独立训练数据拟合参数，保留评估集用于验证。
