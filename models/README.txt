模型文件目录
请将预训练模型文件放在此目录下。

支持的模型格式：
1. garbage_model.h5  - Keras/TensorFlow模型
2. garbage_model.pt  - PyTorch模型
3. garbage_model.pth - PyTorch模型
4. garbage_model.onnx - ONNX模型

模型输入要求：
- 输入尺寸：224 x 224 像素
- 输入格式：RGB彩色图像
- 输出：4个类别的概率分布

如果没有模型文件，系统会自动使用模拟分类模式（基于颜色特征）。
