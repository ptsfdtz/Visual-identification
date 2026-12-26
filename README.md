# Visual-identification

## 软件入口

四个脚本仅在显式运行时启动。导入模块和查看帮助不会打开摄像头、询问编号、读取样本或加载模型。路径以项目目录为基准，可以从其他工作目录启动。

```sh
python src/FaceDetection.py --help
python src/FaceDataCollect.py --help
python src/face_training.py --help
python src/face_recognition.py --help
```

保留项目原有的运行依赖和算法。训练及识别入口会检查当前 OpenCV 是否提供所需的 `cv2.face` 模块。缺少组件、模型、样本目录或分类器时会报告错误。请勿提交本机样本、模型或备份。

## 本地文件保护

- 采集入口可用 `--user-id` 指定非负整数编号。省略时仍提供交互输入。`--samples` 必须为正整数，默认值保持 2000。新样本接续现有序号，文件名冲突时跳过已占用的编号。
- 现有 `face_trainer/trainer.yml` 默认不会覆盖。确认需要更新时才使用 `--update`。脚本先写入临时文件，成功后在同目录保留原文件的独立 `.bak` 入口，再替换模型。发布文件需要本地文件系统支持硬链接。
- 训练脚本保留原项目的目录选择与标签分配方式，不记录每个样本的训练历史。避免对同一批资料重复执行更新。

## 离线测试

在项目根目录运行以下命令。测试只使用标准库、模拟对象和临时占位字节，不需要安装 OpenCV 或准备任何图像和模型。

```sh
python -B -m unittest discover -s tests -v
```
