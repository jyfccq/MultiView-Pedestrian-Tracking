# 行人外观特征

使用 Intel Open Model Zoo 的 FP32 模型 `person-reidentification-retail-0288`。本仓库保留[随模型提供的许可](LICENSE)，不包含模型文件。按[原始清单](https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/intel/person-reidentification-retail-0288/model.yml)获取 FP32 的同名 XML 和 BIN，放在本目录。两者必须和 `app/reid.py` 中的 SHA-384 校验值相符。

从 multiview-v2 目录运行以下命令。

```powershell
python -m pip install openvino
python -c "from app.reid import verify_model; verify_model()"
```

程序在 CPU 上运行 OpenVINO，按 BGR 顺序将行人框裁剪为 128×256，归一化 256 维外观向量后计算余弦相似度。未放置模型时，可以在独立视频入口使用运动跟踪。
