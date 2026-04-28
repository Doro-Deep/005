"""
智能垃圾分类识别系统
Python + OpenCV + 深度学习模型
功能：图片上传识别、摄像头实时识别
分类：可回收物、厨余垃圾、有害垃圾、其他垃圾
"""

import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
import os
import time
from datetime import datetime

# 垃圾分类定义
GARBAGE_CLASSES = {
    0: ("可回收物", "recyclable", "蓝色垃圾桶 - 可循环利用物品", "#2196F3"),
    1: ("厨余垃圾", "kitchen", "绿色垃圾桶 - 易腐烂的生物质废弃物", "#4CAF50"),
    2: ("有害垃圾", "hazardous", "红色垃圾桶 - 对人体健康或自然环境有害的废弃物", "#F44336"),
    3: ("其他垃圾", "other", "灰色垃圾桶 - 除上述垃圾之外的其他生活垃圾", "#9E9E9E")
}

# 各类别常见物品示例
CLASS_EXAMPLES = {
    "可回收物": ["塑料瓶", "易拉罐", "玻璃瓶", "纸张", "金属制品", "旧衣服", "纸箱"],
    "厨余垃圾": ["剩菜剩饭", "果皮", "菜叶", "蛋壳", "鱼骨", "茶渣", "过期食品"],
    "有害垃圾": ["废电池", "过期药品", "废灯管", "温度计", "油漆桶", "杀虫剂", "化妆品"],
    "其他垃圾": ["烟蒂", "陶瓷", "贝壳", "大骨头", "尿不湿", "一次性餐具", "被污染的纸巾"]
}


class GarbageClassifier:
    """
    垃圾分类识别模型类
    支持使用预训练模型进行推理，或使用模拟分类（当模型不可用时）
    """
    
    def __init__(self, model_path=None):
        """
        初始化分类器
        :param model_path: 模型文件路径
        """
        self.model = None
        self.model_path = model_path
        self.use_simulated = False
        
        # 尝试加载预训练模型
        if model_path and os.path.exists(model_path):
            self._load_model()
        else:
            print("未找到预训练模型，将使用模拟分类模式")
            self.use_simulated = True
    
    def _load_model(self):
        """
        加载预训练深度学习模型
        支持多种模型格式：.h5 (TensorFlow/Keras), .pt/.pth (PyTorch), .onnx
        """
        try:
            # 根据文件扩展名选择加载方式
            if self.model_path.endswith('.h5'):
                # TensorFlow/Keras模型
                try:
                    from tensorflow.keras.models import load_model
                    self.model = load_model(self.model_path)
                    print(f"成功加载Keras模型: {self.model_path}")
                except ImportError:
                    print("未安装TensorFlow，切换到模拟模式")
                    self.use_simulated = True
                    
            elif self.model_path.endswith('.pt') or self.model_path.endswith('.pth'):
                # PyTorch模型
                try:
                    import torch
                    self.model = torch.load(self.model_path, map_location='cpu')
                    self.model.eval()
                    print(f"成功加载PyTorch模型: {self.model_path}")
                except ImportError:
                    print("未安装PyTorch，切换到模拟模式")
                    self.use_simulated = True
                    
            elif self.model_path.endswith('.onnx'):
                # ONNX模型
                try:
                    import onnxruntime as ort
                    self.model = ort.InferenceSession(self.model_path)
                    print(f"成功加载ONNX模型: {self.model_path}")
                except ImportError:
                    print("未安装ONNX Runtime，切换到模拟模式")
                    self.use_simulated = True
            else:
                print(f"不支持的模型格式: {self.model_path}")
                self.use_simulated = True
                
        except Exception as e:
            print(f"加载模型时出错: {e}")
            self.use_simulated = True
    
    def preprocess_image(self, image, target_size=(224, 224)):
        """
        图像预处理
        :param image: 输入图像 (numpy数组)
        :param target_size: 目标尺寸
        :return: 预处理后的图像
        """
        # 调整大小
        resized = cv2.resize(image, target_size)
        
        # 归一化
        normalized = resized.astype(np.float32) / 255.0
        
        # 添加批次维度
        if len(normalized.shape) == 3:
            normalized = np.expand_dims(normalized, axis=0)
        
        return normalized
    
    def predict(self, image):
        """
        对图像进行分类预测
        :param image: 输入图像 (numpy数组, BGR格式)
        :return: (预测类别索引, 置信度列表)
        """
        if self.use_simulated:
            return self._simulated_predict(image)
        
        # 真实模型预测
        try:
            preprocessed = self.preprocess_image(image)
            
            # 根据模型类型进行预测
            if self.model_path.endswith('.h5'):
                # Keras预测
                predictions = self.model.predict(preprocessed, verbose=0)
                class_idx = np.argmax(predictions[0])
                confidence = float(predictions[0][class_idx])
                # 生成所有类别的置信度
                confidences = {GARBAGE_CLASSES[i][0]: float(predictions[0][i]) for i in range(4)}
                
            elif self.model_path.endswith('.pt') or self.model_path.endswith('.pth'):
                # PyTorch预测
                import torch
                tensor = torch.from_numpy(preprocessed).permute(0, 3, 1, 2)
                with torch.no_grad():
                    output = self.model(tensor)
                    probabilities = torch.softmax(output, dim=1)
                predictions = probabilities.numpy()[0]
                class_idx = np.argmax(predictions)
                confidence = float(predictions[class_idx])
                confidences = {GARBAGE_CLASSES[i][0]: float(predictions[i]) for i in range(4)}
                
            elif self.model_path.endswith('.onnx'):
                # ONNX预测
                input_name = self.model.get_inputs()[0].name
                output_name = self.model.get_outputs()[0].name
                predictions = self.model.run([output_name], {input_name: preprocessed})[0][0]
                class_idx = np.argmax(predictions)
                confidence = float(predictions[class_idx])
                confidences = {GARBAGE_CLASSES[i][0]: float(predictions[i]) for i in range(4)}
                
            else:
                return self._simulated_predict(image)
            
            return class_idx, confidences
            
        except Exception as e:
            print(f"模型预测出错: {e}")
            return self._simulated_predict(image)
    
    def _simulated_predict(self, image):
        """
        模拟分类（用于演示或模型不可用时）
        基于图像颜色特征进行简单分类
        :param image: 输入图像
        :return: (预测类别索引, 置信度字典)
        """
        try:
            # 转换为RGB
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # 计算平均颜色
            avg_color = np.mean(rgb_image, axis=(0, 1))
            r, g, b = avg_color
            
            # 基于颜色特征的简单启发式分类
            # 绿色/棕色倾向于厨余垃圾
            # 蓝色/透明倾向于可回收物
            # 红色/深色倾向于有害垃圾
            # 中性色倾向于其他垃圾
            
            # 计算颜色特征
            greenness = g / (r + b + 1)  # 绿色倾向
            blueness = b / (r + g + 1)   # 蓝色倾向
            redness = r / (g + b + 1)    # 红色倾向
            brightness = (r + g + b) / 3  # 亮度
            
            # 初始化概率
            probabilities = np.ones(4) * 0.25
            
            # 厨余垃圾: 绿色、棕色、暗色
            if greenness > 0.35 or (g > r and g > b):
                probabilities[1] += 0.3
            if brightness < 120:  # 较暗
                probabilities[1] += 0.1
            
            # 可回收物: 蓝色、亮色、高对比度
            if blueness > 0.35 or (b > r and b > g):
                probabilities[0] += 0.25
            if brightness > 150:  # 较亮
                probabilities[0] += 0.15
            
            # 有害垃圾: 红色、鲜艳颜色
            if redness > 0.38 or (r > g and r > b):
                probabilities[2] += 0.3
            if brightness > 100 and brightness < 180:
                probabilities[2] += 0.1
            
            # 其他垃圾: 中性色、灰度
            color_std = np.std([r, g, b])
            if color_std < 30:  # 颜色差异小，接近灰度
                probabilities[3] += 0.35
            
            # 归一化
            probabilities = probabilities / np.sum(probabilities)
            
            # 获取预测结果
            class_idx = np.argmax(probabilities)
            
            # 构建置信度字典
            confidences = {
                GARBAGE_CLASSES[i][0]: float(probabilities[i])
                for i in range(4)
            }
            
            # 添加随机噪声，避免完全确定性
            confidence_list = list(confidences.values())
            if max(confidence_list) > 0.7:
                # 降低最高置信度，增加随机性
                noise = np.random.uniform(0, 0.15)
                probabilities[class_idx] -= noise
                # 随机分配给其他类别
                other_indices = [i for i in range(4) if i != class_idx]
                for idx in other_indices:
                    probabilities[idx] += noise / 3
            
            # 重新归一化
            probabilities = probabilities / np.sum(probabilities)
            
            # 更新置信度字典
            confidences = {
                GARBAGE_CLASSES[i][0]: float(probabilities[i])
                for i in range(4)
            }
            
            return np.argmax(probabilities), confidences
            
        except Exception as e:
            print(f"模拟分类出错: {e}")
            # 返回随机分类
            probabilities = np.random.dirichlet(np.ones(4) * 2)
            class_idx = np.argmax(probabilities)
            confidences = {
                GARBAGE_CLASSES[i][0]: float(probabilities[i])
                for i in range(4)
            }
            return class_idx, confidences


class GarbageClassificationApp:
    """
    智能垃圾分类识别系统主应用类
    使用tkinter构建GUI界面
    """
    
    def __init__(self, root):
        """
        初始化应用
        :param root: tkinter根窗口
        """
        self.root = root
        self.root.title("智能垃圾分类识别系统")
        self.root.geometry("1200x800")
        self.root.resizable(True, True)
        
        # 设置窗口图标（如果有）
        try:
            # 可以在这里设置窗口图标
            pass
        except:
            pass
        
        # 初始化变量
        self.current_image = None  # 当前显示的图像 (PIL格式)
        self.cv_image = None       # OpenCV格式的图像
        self.cap = None            # 摄像头对象
        self.is_camera_active = False  # 摄像头是否激活
        self.classifier = None     # 分类器
        self.current_result = None # 当前识别结果
        
        # 初始化分类器
        self._init_classifier()
        
        # 创建界面
        self._create_menu()
        self._create_layout()
        self._bind_events()
        
        # 显示欢迎信息
        self._show_welcome_message()
    
    def _init_classifier(self):
        """
        初始化图像分类器
        优先尝试加载预训练模型，否则使用模拟分类
        """
        # 可能的模型路径
        possible_models = [
            os.path.join(os.path.dirname(__file__), "models", "garbage_model.h5"),
            os.path.join(os.path.dirname(__file__), "models", "garbage_model.pt"),
            os.path.join(os.path.dirname(__file__), "models", "garbage_model.onnx"),
        ]
        
        # 尝试加载模型
        loaded = False
        for model_path in possible_models:
            if os.path.exists(model_path):
                self.classifier = GarbageClassifier(model_path)
                loaded = True
                break
        
        # 如果没有找到模型，使用模拟分类
        if not loaded:
            self.classifier = GarbageClassifier()
            print("使用模拟分类模式（适用于演示）")
    
    def _create_menu(self):
        """
        创建菜单栏
        """
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)
        
        # 文件菜单
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="文件", menu=file_menu)
        file_menu.add_command(label="打开图片...", command=self.upload_image)
        file_menu.add_separator()
        file_menu.add_command(label="保存截图", command=self.save_screenshot)
        file_menu.add_separator()
        file_menu.add_command(label="退出", command=self.root.quit)
        
        # 操作菜单
        action_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="操作", menu=action_menu)
        action_menu.add_command(label="打开摄像头", command=self.toggle_camera)
        action_menu.add_command(label="拍照识别", command=self.capture_and_classify)
        action_menu.add_separator()
        action_menu.add_command(label="识别当前图片", command=self.classify_current_image)
        
        # 帮助菜单
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="帮助", menu=help_menu)
        help_menu.add_command(label="使用说明", command=self.show_help)
        help_menu.add_command(label="关于", command=self.show_about)
    
    def _create_layout(self):
        """
        创建主界面布局
        """
        # 主框架
        main_frame = tk.Frame(self.root, bg="#f0f0f0")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # 左侧：图像显示区域
        left_frame = tk.LabelFrame(main_frame, text="图像显示", bg="#f0f0f0", 
                                   font=("Arial", 12, "bold"), padx=10, pady=10)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        # 图像显示标签
        self.image_label = tk.Label(left_frame, text="请上传图片或打开摄像头", 
                                    bg="#ffffff", font=("Arial", 14), 
                                    relief=tk.SUNKEN, borderwidth=2)
        self.image_label.pack(fill=tk.BOTH, expand=True)
        
        # 操作按钮区域
        button_frame = tk.Frame(left_frame, bg="#f0f0f0")
        button_frame.pack(fill=tk.X, pady=(10, 0))
        
        # 上传图片按钮
        self.upload_btn = tk.Button(button_frame, text="📁 上传图片", 
                                    command=self.upload_image,
                                    font=("Arial", 11, "bold"), 
                                    bg="#4CAF50", fg="white",
                                    padx=20, pady=10, relief=tk.RAISED, borderwidth=3)
        self.upload_btn.pack(side=tk.LEFT, padx=(0, 10), fill=tk.X, expand=True)
        
        # 摄像头按钮
        self.camera_btn = tk.Button(button_frame, text="📷 打开摄像头", 
                                    command=self.toggle_camera,
                                    font=("Arial", 11, "bold"), 
                                    bg="#2196F3", fg="white",
                                    padx=20, pady=10, relief=tk.RAISED, borderwidth=3)
        self.camera_btn.pack(side=tk.LEFT, padx=(0, 10), fill=tk.X, expand=True)
        
        # 识别按钮
        self.classify_btn = tk.Button(button_frame, text="🔍 开始识别", 
                                      command=self.classify_current_image,
                                      font=("Arial", 11, "bold"), 
                                      bg="#FF9800", fg="white",
                                      padx=20, pady=10, relief=tk.RAISED, borderwidth=3)
        self.classify_btn.pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        # 右侧：结果显示区域
        right_frame = tk.Frame(main_frame, bg="#f0f0f0")
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # 识别结果区域
        result_frame = tk.LabelFrame(right_frame, text="识别结果", bg="#f0f0f0", 
                                     font=("Arial", 12, "bold"), padx=10, pady=10)
        result_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        # 类别标签
        self.class_label = tk.Label(result_frame, text="--", 
                                    font=("Arial", 24, "bold"), 
                                    bg="#ffffff", fg="#333333",
                                    padx=20, pady=20, relief=tk.SUNKEN)
        self.class_label.pack(fill=tk.X, pady=(0, 10))
        
        # 置信度显示
        confidence_frame = tk.Frame(result_frame, bg="#ffffff", relief=tk.SUNKEN, padx=10, pady=10)
        confidence_frame.pack(fill=tk.BOTH, expand=True)
        
        tk.Label(confidence_frame, text="各类别置信度", font=("Arial", 11, "bold"), 
                bg="#ffffff").pack(anchor=tk.W, pady=(0, 10))
        
        # 创建置信度进度条
        self.confidence_bars = {}
        self.confidence_labels = {}
        
        for i, (class_name, (display_name, _, _, color)) in enumerate(GARBAGE_CLASSES.items()):
            frame = tk.Frame(confidence_frame, bg="#ffffff")
            frame.pack(fill=tk.X, pady=5)
            
            # 类别名称标签
            name_label = tk.Label(frame, text=f"{display_name}:", font=("Arial", 10), 
                                  bg="#ffffff", width=10, anchor=tk.W)
            name_label.pack(side=tk.LEFT)
            
            # 进度条背景
            bar_bg = tk.Frame(frame, bg="#e0e0e0", height=20, relief=tk.SUNKEN)
            bar_bg.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
            bar_bg.pack_propagate(False)
            
            # 进度条
            bar = tk.Frame(bar_bg, bg=color, width=0, height=20)
            bar.pack(side=tk.LEFT, fill=tk.Y)
            
            # 百分比标签
            pct_label = tk.Label(frame, text="0%", font=("Arial", 10, "bold"), 
                                bg="#ffffff", width=6, anchor=tk.E)
            pct_label.pack(side=tk.RIGHT)
            
            self.confidence_bars[display_name] = bar
            self.confidence_labels[display_name] = pct_label
        
        # 分类提示区域
        tip_frame = tk.LabelFrame(right_frame, text="分类提示", bg="#f0f0f0", 
                                  font=("Arial", 12, "bold"), padx=10, pady=10)
        tip_frame.pack(fill=tk.BOTH, expand=True)
        
        # 提示文本
        self.tip_text = tk.Text(tip_frame, font=("Arial", 11), bg="#ffffff", 
                                wrap=tk.WORD, padx=10, pady=10, height=8)
        self.tip_text.pack(fill=tk.BOTH, expand=True)
        self.tip_text.insert(tk.END, "请上传图片或使用摄像头拍照进行垃圾分类识别。\n\n"
                                      "系统支持四种垃圾分类：\n"
                                      "• 可回收物 - 蓝色垃圾桶\n"
                                      "• 厨余垃圾 - 绿色垃圾桶\n"
                                      "• 有害垃圾 - 红色垃圾桶\n"
                                      "• 其他垃圾 - 灰色垃圾桶")
        self.tip_text.config(state=tk.DISABLED)
        
        # 状态栏
        self.status_bar = tk.Label(self.root, text="就绪", 
                                   font=("Arial", 10), 
                                   bg="#333333", fg="white",
                                   padx=10, pady=5, relief=tk.SUNKEN, anchor=tk.W)
        self.status_bar.pack(side=tk.BOTTOM, fill=tk.X)
    
    def _bind_events(self):
        """
        绑定事件处理
        """
        # 窗口大小改变事件
        self.root.bind("<Configure>", self._on_window_resize)
        
        # 键盘快捷键
        self.root.bind("<Control-o>", lambda e: self.upload_image())
        self.root.bind("<Control-c>", lambda e: self.toggle_camera())
        self.root.bind("<space>", lambda e: self.classify_current_image())
    
    def _on_window_resize(self, event):
        """
        窗口大小改变时调整图像显示
        """
        if self.current_image is not None:
            self._display_image(self.current_image)
    
    def _show_welcome_message(self):
        """
        显示欢迎信息
        """
        self.update_status("欢迎使用智能垃圾分类识别系统！请上传图片或打开摄像头开始识别。")
    
    def update_status(self, message):
        """
        更新状态栏显示
        :param message: 要显示的消息
        """
        self.status_bar.config(text=f"{datetime.now().strftime('%H:%M:%S')} - {message}")
    
    def upload_image(self):
        """
        上传图片文件
        """
        file_path = filedialog.askopenfilename(
            title="选择图片文件",
            filetypes=[
                ("图片文件", "*.jpg *.jpeg *.png *.bmp *.gif *.tiff"),
                ("JPEG图片", "*.jpg *.jpeg"),
                ("PNG图片", "*.png"),
                ("所有文件", "*.*")
            ]
        )
        
        if file_path:
            try:
                self.update_status(f"正在加载图片: {os.path.basename(file_path)}...")
                
                # 使用OpenCV读取图片
                self.cv_image = cv2.imread(file_path)
                
                if self.cv_image is None:
                    raise ValueError("无法读取图片文件")
                
                # 转换为PIL格式用于显示
                rgb_image = cv2.cvtColor(self.cv_image, cv2.COLOR_BGR2RGB)
                self.current_image = Image.fromarray(rgb_image)
                
                # 显示图片
                self._display_image(self.current_image)
                
                # 清除之前的识别结果
                self._clear_results()
                
                self.update_status(f"图片加载成功: {os.path.basename(file_path)}")
                messagebox.showinfo("成功", "图片加载成功！点击\"开始识别\"按钮进行分类。")
                
            except Exception as e:
                self.update_status(f"图片加载失败: {e}")
                messagebox.showerror("错误", f"无法加载图片:\n{e}")
    
    def _display_image(self, pil_image):
        """
        在界面上显示图片（保持比例缩放）
        :param pil_image: PIL格式的图像
        """
        if pil_image is None:
            return
        
        # 获取显示区域的尺寸
        label_width = self.image_label.winfo_width()
        label_height = self.image_label.winfo_height()
        
        # 如果标签还没有尺寸，使用默认值
        if label_width < 10 or label_height < 10:
            label_width = 600
            label_height = 400
        
        # 计算缩放比例（保持图像比例）
        img_width, img_height = pil_image.size
        ratio = min(label_width / img_width, label_height / img_height)
        
        # 计算新尺寸
        new_width = int(img_width * ratio)
        new_height = int(img_height * ratio)
        
        # 缩放图像（使用高质量插值）
        resized_image = pil_image.resize((new_width, new_height), Image.LANCZOS)
        
        # 转换为PhotoImage并显示
        self.photo = ImageTk.PhotoImage(resized_image)
        self.image_label.config(image=self.photo, text="")
    
    def toggle_camera(self):
        """
        切换摄像头开关状态
        """
        if self.is_camera_active:
            self._stop_camera()
        else:
            self._start_camera()
    
    def _start_camera(self):
        """
        启动摄像头
        """
        try:
            self.update_status("正在打开摄像头...")
            
            # 尝试打开默认摄像头
            self.cap = cv2.VideoCapture(0)
            
            if not self.cap.isOpened():
                # 尝试其他摄像头索引
                for i in range(1, 3):
                    self.cap = cv2.VideoCapture(i)
                    if self.cap.isOpened():
                        break
            
            if not self.cap.isOpened():
                raise Exception("无法打开摄像头，请检查摄像头连接和权限")
            
            # 设置摄像头分辨率
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            
            self.is_camera_active = True
            self.camera_btn.config(text="📷 关闭摄像头", bg="#F44336")
            
            # 开始视频流更新
            self._update_camera_frame()
            
            self.update_status("摄像头已打开，点击\"拍照识别\"按钮进行拍摄")
            messagebox.showinfo("提示", "摄像头已打开！\n对准要识别的垃圾，点击\"拍照识别\"按钮进行拍摄。")
            
        except Exception as e:
            self.update_status(f"打开摄像头失败: {e}")
            messagebox.showerror("错误", f"无法打开摄像头:\n{e}\n\n请检查：\n1. 摄像头是否正确连接\n2. 是否被其他程序占用\n3. 是否授权摄像头访问")
    
    def _stop_camera(self):
        """
        停止摄像头
        """
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        
        self.is_camera_active = False
        self.camera_btn.config(text="📷 打开摄像头", bg="#2196F3")
        
        self.update_status("摄像头已关闭")
    
    def _update_camera_frame(self):
        """
        更新摄像头帧（实时显示）
        """
        if not self.is_camera_active or self.cap is None:
            return
        
        try:
            # 读取一帧
            ret, frame = self.cap.read()
            
            if ret:
                # 水平翻转（镜像效果）
                frame = cv2.flip(frame, 1)
                
                # 保存当前帧用于拍照
                self.cv_image = frame.copy()
                
                # 转换为PIL格式并显示
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                self.current_image = Image.fromarray(rgb_frame)
                self._display_image(self.current_image)
            
            # 继续更新下一帧
            self.root.after(30, self._update_camera_frame)
            
        except Exception as e:
            print(f"摄像头帧更新错误: {e}")
            self._stop_camera()
    
    def capture_and_classify(self):
        """
        拍照并识别
        """
        if not self.is_camera_active:
            messagebox.showwarning("提示", "请先打开摄像头！")
            return
        
        if self.cv_image is None:
            messagebox.showwarning("提示", "无法获取图像，请检查摄像头")
            return
        
        # 拍照提示
        self.update_status("正在拍照...")
        
        # 停止摄像头实时更新（保留当前帧）
        was_active = self.is_camera_active
        if was_active:
            self._stop_camera()
        
        # 保存当前图像
        self.captured_image = self.cv_image.copy()
        self.captured_pil = self.current_image.copy() if self.current_image else None
        
        # 显示拍照效果
        if self.captured_pil:
            self._display_image(self.captured_pil)
        
        # 进行识别
        self.update_status("正在识别...")
        self._perform_classification(self.captured_image)
    
    def classify_current_image(self):
        """
        识别当前显示的图像
        """
        if self.cv_image is None:
            messagebox.showwarning("提示", "请先上传图片或使用摄像头拍照！")
            return
        
        self.update_status("正在识别...")
        self._perform_classification(self.cv_image)
    
    def _perform_classification(self, image):
        """
        执行图像分类
        :param image: OpenCV格式的图像
        """
        try:
            # 调用分类器进行预测
            start_time = time.time()
            class_idx, confidences = self.classifier.predict(image)
            inference_time = time.time() - start_time
            
            # 获取分类信息
            class_name, _, description, color = GARBAGE_CLASSES[class_idx]
            
            # 保存当前结果
            self.current_result = {
                "class_idx": class_idx,
                "class_name": class_name,
                "confidences": confidences,
                "inference_time": inference_time,
                "description": description,
                "color": color
            }
            
            # 更新界面显示
            self._update_results()
            
            self.update_status(f"识别完成: {class_name} (耗时: {inference_time:.3f}秒)")
            
        except Exception as e:
            self.update_status(f"识别失败: {e}")
            messagebox.showerror("错误", f"识别过程中出错:\n{e}")
    
    def _update_results(self):
        """
        更新识别结果显示
        """
        if self.current_result is None:
            return
        
        result = self.current_result
        class_name = result["class_name"]
        color = result["color"]
        description = result["description"]
        confidences = result["confidences"]
        inference_time = result["inference_time"]
        
        # 更新类别标签
        self.class_label.config(text=class_name, fg=color)
        
        # 更新置信度进度条
        max_confidence = max(confidences.values())
        for display_name in self.confidence_bars:
            confidence = confidences.get(display_name, 0)
            bar = self.confidence_bars[display_name]
            label = self.confidence_labels[display_name]
            
            # 更新进度条宽度
            pct = confidence * 100
            bar_width = int(pct)  # 百分比宽度
            
            # 更新UI
            bar.config(width=bar_width)
            label.config(text=f"{pct:.1f}%")
            
            # 高亮显示最高置信度的类别
            if confidence == max_confidence:
                label.config(fg=result["color"])
            else:
                label.config(fg="#333333")
        
        # 更新分类提示
        self.tip_text.config(state=tk.NORMAL)
        self.tip_text.delete(1.0, tk.END)
        
        tip_content = f"""识别结果: {class_name}

分类提示:
{description}

常见物品示例:
"""
        # 添加该类别的常见物品
        examples = CLASS_EXAMPLES.get(class_name, [])
        for example in examples:
            tip_content += f"  • {example}\n"
        
        tip_content += f"\n推理耗时: {inference_time:.3f} 秒"
        
        if self.classifier.use_simulated:
            tip_content += "\n\n注意: 当前使用模拟分类模式（演示用途）"
            tip_content += "\n如需真实识别，请配置深度学习模型。"
        
        self.tip_text.insert(tk.END, tip_content)
        self.tip_text.config(state=tk.DISABLED)
    
    def _clear_results(self):
        """
        清除识别结果显示
        """
        self.current_result = None
        
        # 重置类别标签
        self.class_label.config(text="--", fg="#333333")
        
        # 重置置信度进度条
        for display_name in self.confidence_bars:
            self.confidence_bars[display_name].config(width=0)
            self.confidence_labels[display_name].config(text="0%", fg="#333333")
        
        # 重置提示文本
        self.tip_text.config(state=tk.NORMAL)
        self.tip_text.delete(1.0, tk.END)
        self.tip_text.insert(tk.END, "请上传图片或使用摄像头拍照进行垃圾分类识别。\n\n"
                                      "系统支持四种垃圾分类：\n"
                                      "• 可回收物 - 蓝色垃圾桶\n"
                                      "• 厨余垃圾 - 绿色垃圾桶\n"
                                      "• 有害垃圾 - 红色垃圾桶\n"
                                      "• 其他垃圾 - 灰色垃圾桶")
        self.tip_text.config(state=tk.DISABLED)
    
    def save_screenshot(self):
        """
        保存当前截图
        """
        if self.current_image is None:
            messagebox.showwarning("提示", "没有可保存的图像！")
            return
        
        try:
            # 生成默认文件名
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            default_name = f"garbage_classification_{timestamp}.png"
            
            # 选择保存路径
            file_path = filedialog.asksaveasfilename(
                title="保存截图",
                defaultextension=".png",
                initialfile=default_name,
                filetypes=[
                    ("PNG图片", "*.png"),
                    ("JPEG图片", "*.jpg"),
                    ("所有文件", "*.*")
                ]
            )
            
            if file_path:
                # 保存图像
                if self.current_result:
                    # 如果有识别结果，可以添加标注
                    # 这里简单保存原图
                    self.current_image.save(file_path)
                else:
                    self.current_image.save(file_path)
                
                self.update_status(f"截图已保存: {file_path}")
                messagebox.showinfo("成功", f"截图已保存到:\n{file_path}")
                
        except Exception as e:
            self.update_status(f"保存截图失败: {e}")
            messagebox.showerror("错误", f"保存截图失败:\n{e}")
    
    def show_help(self):
        """
        显示帮助对话框
        """
        help_text = """智能垃圾分类识别系统 - 使用说明

【功能介绍】
本系统支持以下功能：
1. 图片上传识别 - 上传本地图片进行垃圾分类
2. 摄像头实时识别 - 使用摄像头拍照进行识别
3. 四种垃圾类别识别：
   - 可回收物（蓝色）
   - 厨余垃圾（绿色）
   - 有害垃圾（红色）
   - 其他垃圾（灰色）

【操作步骤】
方式一：上传图片识别
1. 点击"上传图片"按钮
2. 选择要识别的图片文件（支持jpg、png等格式）
3. 图片加载后，点击"开始识别"按钮
4. 查看识别结果和分类提示

方式二：摄像头拍照识别
1. 点击"打开摄像头"按钮
2. 对准要识别的物品
3. 点击"拍照识别"按钮进行拍摄和识别
4. 查看识别结果

【快捷键】
Ctrl+O - 打开图片
Ctrl+C - 开关摄像头
空格键 - 开始识别

【关于模型】
系统默认使用模拟分类模式（基于颜色特征）。
如需使用真实深度学习模型，请参考项目文档配置预训练模型。

【技术支持】
Python + OpenCV + Tkinter + 深度学习
"""
        
        # 创建帮助窗口
        help_window = tk.Toplevel(self.root)
        help_window.title("使用说明")
        help_window.geometry("600x500")
        help_window.resizable(False, False)
        
        # 文本显示
        text_widget = tk.Text(help_window, font=("Arial", 10), wrap=tk.WORD, padx=20, pady=20)
        text_widget.pack(fill=tk.BOTH, expand=True)
        text_widget.insert(tk.END, help_text)
        text_widget.config(state=tk.DISABLED)
        
        # 滚动条
        scrollbar = tk.Scrollbar(help_window, command=text_widget.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        text_widget.config(yscrollcommand=scrollbar.set)
        
        # 确定按钮
        ok_btn = tk.Button(help_window, text="确定", command=help_window.destroy,
                          font=("Arial", 10), padx=30, pady=5)
        ok_btn.pack(pady=10)
    
    def show_about(self):
        """
        显示关于对话框
        """
        about_text = """智能垃圾分类识别系统

版本：1.0
开发环境：Python 3.x
技术栈：Tkinter + OpenCV + 深度学习

功能：
- 图片上传识别
- 摄像头实时识别
- 四种垃圾分类

适用场景：
- 课程设计
- 学习演示
- 垃圾分类教育

特别说明：
本版本默认使用模拟分类模式进行演示。
如需真实识别效果，请配置预训练深度学习模型。
"""
        
        messagebox.showinfo("关于", about_text)
    
    def on_closing(self):
        """
        窗口关闭时的清理工作
        """
        # 释放摄像头
        if self.cap is not None:
            self.cap.release()
        
        # 销毁窗口
        self.root.destroy()


def main():
    """
    主函数 - 启动应用程序
    """
    # 创建主窗口
    root = tk.Tk()
    
    # 设置窗口关闭事件
    app = GarbageClassificationApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    
    # 显示窗口并进入主循环
    root.mainloop()


if __name__ == "__main__":
    main()
