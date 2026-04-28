# 智能垃圾分类识别系统

## 项目简介
这是一个基于Python + OpenCV + 深度学习的智能垃圾分类识别系统，支持图片上传识别和摄像头实时识别两种模式，可识别四种垃圾类别。

## 功能特点
- 📁 **图片上传识别**：支持上传本地图片进行垃圾分类
- 📷 **摄像头实时识别**：支持使用电脑摄像头进行实时拍照识别
- 🎯 **四种垃圾分类**：可回收物、厨余垃圾、有害垃圾、其他垃圾
- 📊 **置信度显示**：实时显示各类别的识别置信度
- 💡 **分类提示**：给出详细的分类提示和常见物品示例
- 🎨 **简洁界面**：基于Tkinter的图形用户界面
- 📝 **详细注释**：代码带有完整的中文注释

## 项目结构
```
智能垃圾分类识别系统/
├── main.py              # 主程序文件
├── requirements.txt    # 依赖库列表
├── README.md         # 项目说明文档
├── models/           # 模型文件目录
│   └── (存放预训练模型)
├── test_images/     # 测试图片目录
│   └── (存放测试用图片)
└── screenshots/    # 截图保存目录
    └── (自动保存的截图)
```

## 环境配置步骤

### 第一步：安装Python环境
1. 下载并安装Python 3.8或更高版本
   - 下载地址：https://www.python.org/downloads/
   - 安装时勾选"Add Python to PATH"

### 第二步：创建虚拟环境（推荐）
```bash
# 创建虚拟环境
python -m venv venv

# 激活虚拟环境
# Windows:
venv\Scripts\activate

# macOS/Linux:
source venv/bin/activate
```

### 第三步：安装依赖库
```bash
# 基础依赖（必须安装）
pip install opencv-python pillow numpy

# 或者使用requirements.txt安装
pip install -r requirements.txt
```

### 依赖库说明
| 库名 | 版本 | 用途 |
|------|------|------|
| opencv-python | 4.5+ | 图像处理和摄像头操作 |
| pillow | 8.0+ | 图像格式转换和显示 |
| numpy | 1.19+ | 数值计算和数组操作 |
| tensorflow | 2.0+ | 深度学习框架（可选，用于加载Keras模型） |
| torch | 1.7+ | PyTorch框架（可选，用于加载PyTorch模型） |
| onnxruntime | 1.10+ | ONNX模型推理（可选，用于加载ONNX模型） |

## 运行程序

### 方式一：直接运行
```bash
python main.py
```

### 方式二：使用IDE运行
1. 使用PyCharm、VS Code等IDE打开项目
2. 右键点击 `main.py`
3. 选择"Run"运行

## 使用方法

### 一、图片上传识别
1. 点击界面上的 **"📁 上传图片"** 按钮
2. 在文件对话框中选择要识别的图片（支持jpg、jpeg、png、bmp、gif等格式）
3. 图片加载成功后，点击 **"🔍 开始识别"** 按钮
4. 查看右侧的识别结果和分类提示

### 二、摄像头实时识别
1. 点击 **"📷 打开摄像头"** 按钮
2. 等待摄像头启动（首次使用可能需要授权）
3. 将摄像头对准要识别的垃圾物品
4. 点击 **"🔍 开始识别"** 按钮进行拍照识别
5. 查看识别结果

### 三、快捷键操作
- `Ctrl + O`：打开图片
- `Ctrl + C`：开关摄像头
- `空格键`：开始识别

## 垃圾分类说明

### 四种垃圾类别

| 类别 | 垃圾桶颜色 | 定义 | 常见物品 |
|------|-----------|------|----------|
| 可回收物 | 蓝色 | 可循环利用的物品 | 塑料瓶、易拉罐、玻璃瓶、纸张、金属制品、旧衣服、纸箱 |
| 厨余垃圾 | 绿色 | 易腐烂的生物质废弃物 | 剩菜剩饭、果皮、菜叶、蛋壳、鱼骨、茶渣、过期食品 |
| 有害垃圾 | 红色 | 对人体健康或自然环境有害的废弃物 | 废电池、过期药品、废灯管、温度计、油漆桶、杀虫剂、化妆品 |
| 其他垃圾 | 灰色 | 除上述垃圾之外的其他生活垃圾 | 烟蒂、陶瓷、贝壳、大骨头、尿不湿、一次性餐具、被污染的纸巾 |

## 深度学习模型配置

### 模型支持格式
系统支持以下三种模型格式：
1. **Keras模型** (`.h5`) - 使用TensorFlow/Keras训练
2. **PyTorch模型** (`.pt` 或 `.pth`)
3. **ONNX模型** (`.onnx`) - 通用模型格式

### 模型放置位置
将预训练模型文件放入 `models/` 目录下，程序会自动检测并加载。

### 模型输入要求
- 输入尺寸：224 x 224 像素（可在代码中修改）
- 输入格式：RGB彩色图像
- 输出：4个类别的概率分布

### 简单的模型训练示例（可选）

如果你想训练自己的模型，可以参考以下步骤：

#### 1. 准备数据集
```
dataset/
├── train/
│   ├── recyclable/      # 可回收物图片
│   ├── kitchen/          # 厨余垃圾图片
│   ├── hazardous/        # 有害垃圾图片
│   └── other/            # 其他垃圾图片
└── val/
    ├── recyclable/
    ├── kitchen/
    ├── hazardous/
    └── other/
```

#### 2. 使用Keras训练简单模型
```python
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# 数据增强
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    validation_split=0.2
)

# 加载训练数据
train_generator = train_datagen.flow_from_directory(
    'dataset/train',
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    subset='training'
)

# 构建模型
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
predictions = Dense(4, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

# 训练模型
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(train_generator, epochs=20)

# 保存模型
model.save('models/garbage_model.h5')
```

## 模拟分类模式说明
在没有配置深度学习模型时，系统会自动使用**模拟分类模式**。

### 模拟分类原理
- 基于图像颜色特征进行简单分类：
  - 绿色/棕色 → 厨余垃圾
  - 蓝色/亮色 → 可回收物
  - 红色/深色 → 有害垃圾
  - 中性色/灰度 → 其他垃圾

### 注意事项
1. 模拟分类模式仅供演示和学习使用
2. 识别结果基于颜色特征，准确率有限
3. 如需真实识别效果，请配置预训练深度学习模型

## 常见问题解答

### Q1: 无法打开摄像头？
**A:** 请检查以下几点：
1. 确认摄像头已正确连接
2. 确认摄像头未被其他程序占用
3. 确认已授权摄像头访问权限
4. 尝试修改代码中的摄像头索引（默认为0，可尝试1、2等）

### Q2: 图片无法加载？
**A:** 请检查：
1. 图片格式是否支持（jpg、png、bmp等）
2. 图片文件是否损坏
3. 文件路径是否包含中文或特殊字符

### Q3: 如何提高识别准确率？
**A:** 
1. 配置真实的深度学习模型（见"深度学习模型配置"章节）
2. 确保拍摄的图片清晰、光线充足
3. 垃圾物品尽量占据画面中心
4. 背景尽量简洁

### Q4: 支持哪些图片格式？
**A:** 支持以下格式：
- JPEG/JPG (*.jpg, *.jpeg)
- PNG (*.png)
- BMP (*.bmp)
- GIF (*.gif)
- TIFF (*.tiff)

## 技术实现细节

### 核心模块说明

#### 1. `GarbageClassifier` 类
- 负责图像分类识别
- 支持多种深度学习模型格式
- 提供模拟分类作为备选方案

#### 2. `GarbageClassificationApp` 类
- 主应用类，负责GUI界面
- 包含图片上传、摄像头控制、结果显示等功能

#### 3. 主要功能函数
- `upload_image()`: 上传并显示图片
- `toggle_camera()`: 开关摄像头
- `classify_current_image()`: 识别当前图像
- `_perform_classification()`: 执行分类识别
- `_update_results()`: 更新结果显示

### 界面布局
- 左侧：图像显示区域 + 操作按钮
- 右侧：识别结果 + 置信度进度条 + 分类提示
- 底部：状态栏

## 课程设计提交说明

### 项目亮点
1. **完整的GUI界面**：基于Tkinter的图形用户界面
2. **双重识别方式**：支持图片上传和摄像头实时识别
3. **模块化设计**：代码结构清晰，便于理解和扩展
4. **详细注释**：所有关键代码都带有中文注释
5. **可扩展性**：支持接入真实深度学习模型
6. **用户友好**：包含帮助文档、使用说明、常见问题

### 可扩展方向
1. 添加更多垃圾类别
2. 集成物体检测（定位垃圾位置
3. 添加语音播报功能
4. 实现历史记录功能
5. 支持批量图片识别
6. 导出识别结果分析统计

## 版本历史
- v1.0 (2024-04-28)：初始版本发布
  - 实现基本GUI界面
  - 支持图片上传识别
  - 支持摄像头实时识别
  - 四种垃圾分类
  - 置信度显示
  - 模拟分类模式

## 许可证
本项目仅供学习和课程设计使用。

## 联系方式
如有问题或建议，欢迎交流学习。
