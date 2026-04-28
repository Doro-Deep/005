"""
智能垃圾分类识别系统
Python + OpenCV + 深度学习模型
功能：图片上传识别、摄像头实时识别
分类：可回收物、厨余垃圾、有害垃圾、其他垃圾

版本：2.0
更新内容：
1. 优化模拟分类算法，增加多种特征提取（RGB/HSV/灰度/边缘/直方图）
2. 修复摄像头关闭后无法重新开启的问题（完善资源释放逻辑）
3. 使用多线程优化识别过程，避免界面卡顿
4. 添加识别结果历史记录保存功能（CSV+图片）
5. 修复窗口大小变化时图片显示异常的问题（防抖机制）
"""

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import cv2
import numpy as np
import os
import time
from datetime import datetime
import threading
import csv

# ==================== 全局常量定义 ====================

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

# 历史记录文件路径
HISTORY_FILE = os.path.join(os.path.dirname(__file__), "classification_history.csv")
HISTORY_IMAGE_DIR = os.path.join(os.path.dirname(__file__), "history_images")


# ==================== 特征提取器 ====================

class FeatureExtractor:
    """
    图像特征提取器
    用于模拟分类模式，提取多种特征提高分类准确率
    """
    
    @staticmethod
    def extract_all_features(image):
        """提取所有特征"""
        features = {}
        features.update(FeatureExtractor._extract_rgb_features(image))
        features.update(FeatureExtractor._extract_hsv_features(image))
        features.update(FeatureExtractor._extract_gray_features(image))
        features.update(FeatureExtractor._extract_edge_features(image))
        features.update(FeatureExtractor._extract_histogram_features(image))
        return features
    
    @staticmethod
    def _extract_rgb_features(image):
        """提取RGB颜色空间特征"""
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        r, g, b = cv2.split(rgb)
        features = {}
        
        features['r_mean'] = np.mean(r)
        features['g_mean'] = np.mean(g)
        features['b_mean'] = np.mean(b)
        features['r_std'] = np.std(r)
        features['g_std'] = np.std(g)
        features['b_std'] = np.std(b)
        features['r_max'] = np.max(r)
        features['g_max'] = np.max(g)
        features['b_max'] = np.max(b)
        features['r_min'] = np.min(r)
        features['g_min'] = np.min(g)
        features['b_min'] = np.min(b)
        
        total = features['r_mean'] + features['g_mean'] + features['b_mean'] + 1e-6
        features['r_ratio'] = features['r_mean'] / total
        features['g_ratio'] = features['g_mean'] / total
        features['b_ratio'] = features['b_mean'] / total
        
        features['is_red_dominant'] = features['r_mean'] > features['g_mean'] and features['r_mean'] > features['b_mean']
        features['is_green_dominant'] = features['g_mean'] > features['r_mean'] and features['g_mean'] > features['b_mean']
        features['is_blue_dominant'] = features['b_mean'] > features['r_mean'] and features['b_mean'] > features['g_mean']
        
        features['brightness'] = total / 3
        
        max_val = max(features['r_mean'], features['g_mean'], features['b_mean'])
        min_val = min(features['r_mean'], features['g_mean'], features['b_mean'])
        features['saturation_rgb'] = (max_val - min_val) / (max_val + 1e-6)
        
        return features
    
    @staticmethod
    def _extract_hsv_features(image):
        """提取HSV颜色空间特征"""
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        features = {}
        
        features['h_mean'] = np.mean(h)
        features['s_mean'] = np.mean(s)
        features['v_mean'] = np.mean(v)
        features['h_std'] = np.std(h)
        features['s_std'] = np.std(s)
        features['v_std'] = np.std(v)
        
        h_flat = h.flatten()
        s_flat = s.flatten()
        
        red_mask = ((h_flat >= 0) & (h_flat <= 10)) | ((h_flat >= 170) & (h_flat <= 179))
        features['red_pixel_ratio'] = np.sum(red_mask) / len(h_flat)
        
        green_mask = (h_flat >= 35) & (h_flat <= 77)
        features['green_pixel_ratio'] = np.sum(green_mask) / len(h_flat)
        
        blue_mask = (h_flat >= 100) & (h_flat <= 124)
        features['blue_pixel_ratio'] = np.sum(blue_mask) / len(h_flat)
        
        yellow_mask = (h_flat >= 20) & (h_flat <= 40)
        features['yellow_pixel_ratio'] = np.sum(yellow_mask) / len(h_flat)
        
        brown_mask = (h_flat >= 10) & (h_flat <= 30)
        features['brown_pixel_ratio'] = np.sum(brown_mask) / len(h_flat)
        
        high_sat_mask = s_flat > 100
        features['high_saturation_ratio'] = np.sum(high_sat_mask) / len(s_flat)
        
        low_sat_mask = s_flat < 50
        features['low_saturation_ratio'] = np.sum(low_sat_mask) / len(s_flat)
        
        return features
    
    @staticmethod
    def _extract_gray_features(image):
        """提取灰度图像特征"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        features = {}
        
        features['gray_mean'] = np.mean(gray)
        features['gray_std'] = np.std(gray)
        features['gray_max'] = np.max(gray)
        features['gray_min'] = np.min(gray)
        features['contrast'] = features['gray_max'] - features['gray_min']
        
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        hist = hist.flatten()
        
        features['dark_ratio'] = np.sum(hist[:85]) / np.sum(hist)
        features['mid_ratio'] = np.sum(hist[85:170]) / np.sum(hist)
        features['bright_ratio'] = np.sum(hist[170:]) / np.sum(hist)
        
        hist_normalized = hist / np.sum(hist)
        features['entropy'] = -np.sum(hist_normalized * np.log2(hist_normalized + 1e-10))
        
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        features['texture_variance'] = laplacian.var()
        
        return features
    
    @staticmethod
    def _extract_edge_features(image):
        """提取边缘和形状特征"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        features = {}
        
        edges = cv2.Canny(gray, 50, 150)
        features['edge_ratio'] = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
        features['edge_density'] = np.sum(edges > 0)
        
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=50, minLineLength=30, maxLineGap=10)
        features['line_count'] = len(lines) if lines is not None else 0
        
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            features['contour_count'] = len(contours)
            areas = [cv2.contourArea(c) for c in contours]
            features['max_contour_area'] = max(areas) if areas else 0
            features['total_contour_area'] = sum(areas)
            features['avg_contour_area'] = np.mean(areas) if areas else 0
            
            perimeters = [cv2.arcLength(c, True) for c in contours]
            features['avg_perimeter'] = np.mean(perimeters) if perimeters else 0
            
            if areas and max(areas) > 0:
                max_idx = areas.index(max(areas))
                if perimeters[max_idx] > 0:
                    circularity = 4 * np.pi * areas[max_idx] / (perimeters[max_idx] ** 2)
                    features['max_circularity'] = circularity
                    features['is_likely_circular'] = circularity > 0.7
                else:
                    features['max_circularity'] = 0
                    features['is_likely_circular'] = False
            else:
                features['max_circularity'] = 0
                features['is_likely_circular'] = False
        else:
            features['contour_count'] = 0
            features['max_contour_area'] = 0
            features['total_contour_area'] = 0
            features['avg_contour_area'] = 0
            features['avg_perimeter'] = 0
            features['max_circularity'] = 0
            features['is_likely_circular'] = False
        
        return features
    
    @staticmethod
    def _extract_histogram_features(image):
        """提取颜色直方图特征"""
        features = {}
        for i, color in enumerate(['b', 'g', 'r']):
            hist = cv2.calcHist([image], [i], None, [64], [0, 256])
            hist = hist.flatten()
            peak_idx = np.argmax(hist)
            features[f'{color}_hist_peak'] = peak_idx * 4
            features[f'{color}_hist_energy'] = np.sum(hist ** 2)
            features[f'{color}_hist_mean'] = np.sum(np.arange(64) * hist) / np.sum(hist)
        return features


# ==================== 高级模拟分类器 ====================

class AdvancedSimulatedClassifier:
    """
    高级模拟分类器
    使用多种特征和启发式规则进行分类，提高准确率
    """
    
    def __init__(self):
        self.feature_extractor = FeatureExtractor()
    
    def classify(self, image):
        try:
            features = self.feature_extractor.extract_all_features(image)
            scores = np.zeros(4)
            
            # 厨余垃圾评分
            kitchen_score = 0
            if features.get('green_pixel_ratio', 0) > 0.15:
                kitchen_score += 2.5
            if features.get('brown_pixel_ratio', 0) > 0.1:
                kitchen_score += 1.5
            if features.get('yellow_pixel_ratio', 0) > 0.1:
                kitchen_score += 1.0
            if features.get('is_green_dominant', False):
                kitchen_score += 2.0
            if features.get('g_ratio', 0) > 0.38:
                kitchen_score += 1.5
            brightness = features.get('brightness', 128)
            if 60 < brightness < 180:
                kitchen_score += 1.0
            if features.get('texture_variance', 0) > 50:
                kitchen_score += 0.5
            scores[1] = kitchen_score
            
            # 可回收物评分
            recyclable_score = 0
            if features.get('blue_pixel_ratio', 0) > 0.1:
                recyclable_score += 1.5
            if features.get('is_blue_dominant', False):
                recyclable_score += 1.5
            if features.get('b_ratio', 0) > 0.38:
                recyclable_score += 1.0
            if features.get('brightness', 0) > 160:
                recyclable_score += 2.0
            if features.get('bright_ratio', 0) > 0.4:
                recyclable_score += 1.5
            if features.get('low_saturation_ratio', 0) > 0.4:
                recyclable_score += 1.0
            if features.get('is_likely_circular', False):
                recyclable_score += 2.0
            if features.get('line_count', 0) > 3:
                recyclable_score += 1.0
            if features.get('contrast', 0) > 100:
                recyclable_score += 1.0
            scores[0] = recyclable_score
            
            # 有害垃圾评分
            hazardous_score = 0
            if features.get('red_pixel_ratio', 0) > 0.08:
                hazardous_score += 2.5
            if features.get('is_red_dominant', False):
                hazardous_score += 2.0
            if features.get('r_ratio', 0) > 0.38:
                hazardous_score += 1.5
            if features.get('high_saturation_ratio', 0) > 0.3:
                hazardous_score += 2.0
            if features.get('s_mean', 0) > 120:
                hazardous_score += 1.0
            scores[2] = hazardous_score
            
            # 其他垃圾评分
            other_score = 0
            if features.get('low_saturation_ratio', 0) > 0.5:
                other_score += 2.0
            if features.get('s_mean', 0) < 60:
                other_score += 1.5
            if features.get('contrast', 0) < 80:
                other_score += 1.0
            if features.get('edge_ratio', 0) < 0.03:
                other_score += 1.0
            if features.get('texture_variance', 100) < 50:
                other_score += 0.5
            if features.get('entropy', 5) < 4:
                other_score += 0.5
            scores[3] = other_score
            
            # 特殊规则
            if features.get('green_pixel_ratio', 0) > 0.25 and features.get('texture_variance', 0) > 30:
                scores[1] += 3.0
            if features.get('brightness', 0) > 180 and features.get('low_saturation_ratio', 0) > 0.6:
                scores[0] += 2.5
            if features.get('red_pixel_ratio', 0) > 0.1 and features.get('s_mean', 0) > 130:
                scores[2] += 3.0
            if features.get('low_saturation_ratio', 0) > 0.7:
                scores[3] += 2.0
            if features.get('is_likely_circular', False) and features.get('max_circularity', 0) > 0.8:
                scores[0] += 2.5
            
            # Softmax转换
            scores_shifted = scores - np.max(scores)
            exp_scores = np.exp(scores_shifted)
            probabilities = exp_scores / np.sum(exp_scores)
            
            # 添加噪声
            alpha = 3.0
            noise = np.random.dirichlet(np.ones(4) * alpha)
            blend_factor = 0.85
            probabilities = blend_factor * probabilities + (1 - blend_factor) * noise
            probabilities = probabilities / np.sum(probabilities)
            
            class_idx = int(np.argmax(probabilities))
            confidences = {
                GARBAGE_CLASSES[i][0]: float(probabilities[i])
                for i in range(4)
            }
            
            return class_idx, confidences
            
        except Exception as e:
            print(f"高级模拟分类出错: {e}")
            probabilities = np.ones(4) / 4
            class_idx = np.random.randint(0, 4)
            confidences = {GARBAGE_CLASSES[i][0]: float(probabilities[i]) for i in range(4)}
            return class_idx, confidences


# ==================== 垃圾分类器 ====================

class GarbageClassifier:
    """垃圾分类识别模型类"""
    
    def __init__(self, model_path=None):
        self.model = None
        self.model_path = model_path
        self.use_simulated = False
        self.advanced_classifier = AdvancedSimulatedClassifier()
        
        if model_path and os.path.exists(model_path):
            self._load_model()
        else:
            print("未找到预训练模型，将使用高级模拟分类模式")
            self.use_simulated = True
    
    def _load_model(self):
        try:
            if self.model_path.endswith('.h5'):
                try:
                    from tensorflow.keras.models import load_model
                    self.model = load_model(self.model_path)
                    print(f"成功加载Keras模型: {self.model_path}")
                except ImportError:
                    print("未安装TensorFlow，切换到高级模拟模式")
                    self.use_simulated = True
            elif self.model_path.endswith('.pt') or self.model_path.endswith('.pth'):
                try:
                    import torch
                    self.model = torch.load(self.model_path, map_location='cpu')
                    self.model.eval()
                    print(f"成功加载PyTorch模型: {self.model_path}")
                except ImportError:
                    print("未安装PyTorch，切换到高级模拟模式")
                    self.use_simulated = True
            elif self.model_path.endswith('.onnx'):
                try:
                    import onnxruntime as ort
                    self.model = ort.InferenceSession(self.model_path)
                    print(f"成功加载ONNX模型: {self.model_path}")
                except ImportError:
                    print("未安装ONNX Runtime，切换到高级模拟模式")
                    self.use_simulated = True
            else:
                print(f"不支持的模型格式: {self.model_path}")
                self.use_simulated = True
        except Exception as e:
            print(f"加载模型时出错: {e}")
            self.use_simulated = True
    
    def preprocess_image(self, image, target_size=(224, 224)):
        resized = cv2.resize(image, target_size)
        normalized = resized.astype(np.float32) / 255.0
        if len(normalized.shape) == 3:
            normalized = np.expand_dims(normalized, axis=0)
        return normalized
    
    def predict(self, image):
        if self.use_simulated:
            return self.advanced_classifier.classify(image)
        
        try:
            preprocessed = self.preprocess_image(image)
            
            if self.model_path.endswith('.h5'):
                predictions = self.model.predict(preprocessed, verbose=0)
                class_idx = np.argmax(predictions[0])
                confidences = {GARBAGE_CLASSES[i][0]: float(predictions[0][i]) for i in range(4)}
            elif self.model_path.endswith('.pt') or self.model_path.endswith('.pth'):
                import torch
                tensor = torch.from_numpy(preprocessed).permute(0, 3, 1, 2)
                with torch.no_grad():
                    output = self.model(tensor)
                    probabilities = torch.softmax(output, dim=1)
                predictions = probabilities.numpy()[0]
                class_idx = np.argmax(predictions)
                confidences = {GARBAGE_CLASSES[i][0]: float(predictions[i]) for i in range(4)}
            elif self.model_path.endswith('.onnx'):
                input_name = self.model.get_inputs()[0].name
                output_name = self.model.get_outputs()[0].name
                predictions = self.model.run([output_name], {input_name: preprocessed})[0][0]
                class_idx = np.argmax(predictions)
                confidences = {GARBAGE_CLASSES[i][0]: float(predictions[i]) for i in range(4)}
            else:
                return self.advanced_classifier.classify(image)
            
            return class_idx, confidences
            
        except Exception as e:
            print(f"模型预测出错: {e}")
            return self.advanced_classifier.classify(image)


# ==================== 历史记录管理器 ====================

class ClassificationHistory:
    """识别历史记录管理器"""
    
    def __init__(self, history_file=HISTORY_FILE, image_dir=HISTORY_IMAGE_DIR):
        self.history_file = history_file
        self.image_dir = image_dir
        os.makedirs(os.path.dirname(history_file) if os.path.dirname(history_file) else '.', exist_ok=True)
        os.makedirs(image_dir, exist_ok=True)
        self._init_csv()
    
    def _init_csv(self):
        if not os.path.exists(self.history_file):
            try:
                with open(self.history_file, 'w', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        '序号', '时间', '识别类别', '置信度', 
                        '可回收物', '厨余垃圾', '有害垃圾', '其他垃圾',
                        '识别模式', '图片路径', '推理耗时(秒)'
                    ])
            except Exception as e:
                print(f"初始化历史记录文件失败: {e}")
    
    def add_record(self, class_name, confidences, inference_time, 
                   recognition_mode="模拟", cv_image=None):
        try:
            timestamp = datetime.now()
            record_id = int(timestamp.timestamp())
            time_str = timestamp.strftime('%Y-%m-%d %H:%M:%S')
            
            image_path = ""
            if cv_image is not None:
                image_filename = f"history_{record_id}.png"
                image_path = os.path.join(self.image_dir, image_filename)
                try:
                    cv2.imwrite(image_path, cv_image)
                except Exception as e:
                    print(f"保存历史图片失败: {e}")
                    image_path = ""
            
            recyclable_conf = confidences.get("可回收物", 0)
            kitchen_conf = confidences.get("厨余垃圾", 0)
            hazardous_conf = confidences.get("有害垃圾", 0)
            other_conf = confidences.get("其他垃圾", 0)
            max_confidence = max(confidences.values())
            
            with open(self.history_file, 'a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([
                    record_id, time_str, class_name, f"{max_confidence:.4f}",
                    f"{recyclable_conf:.4f}", f"{kitchen_conf:.4f}", 
                    f"{hazardous_conf:.4f}", f"{other_conf:.4f}",
                    recognition_mode, image_path, f"{inference_time:.3f}"
                ])
            
            return record_id
            
        except Exception as e:
            print(f"添加历史记录失败: {e}")
            return None
    
    def get_recent_records(self, count=10):
        try:
            if not os.path.exists(self.history_file):
                return []
            with open(self.history_file, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                records = list(reader)
            return records[-count:] if len(records) > count else records
        except Exception as e:
            print(f"读取历史记录失败: {e}")
            return []
    
    def get_statistics(self):
        try:
            if not os.path.exists(self.history_file):
                return {"total": 0, "classes": {}}
            with open(self.history_file, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                records = list(reader)
            total = len(records)
            class_counts = {}
            for record in records:
                class_name = record.get('识别类别', '未知')
                class_counts[class_name] = class_counts.get(class_name, 0) + 1
            return {"total": total, "classes": class_counts}
        except Exception as e:
            print(f"获取统计信息失败: {e}")
            return {"total": 0, "classes": {}}


# ==================== 主应用类 ====================

class GarbageClassificationApp:
    """智能垃圾分类识别系统主应用类 v2.0"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("智能垃圾分类识别系统 v2.0")
        self.root.geometry("1200x800")
        self.root.resizable(True, True)
        
        # 窗口大小变化防抖
        self._resize_after_id = None
        self._resize_delay = 200
        
        # 状态变量
        self.current_image = None
        self.cv_image = None
        self.cap = None
        self.is_camera_active = False
        self.camera_after_id = None
        self.classifier = None
        self.current_result = None
        self.history_manager = ClassificationHistory()
        
        # 多线程相关
        self.is_classifying = False
        self.classify_thread = None
        
        self._init_classifier()
        self._create_menu()
        self._create_layout()
        self._bind_events()
        self._show_welcome_message()
    
    def _init_classifier(self):
        possible_models = [
            os.path.join(os.path.dirname(__file__), "models", "garbage_model.h5"),
            os.path.join(os.path.dirname(__file__), "models", "garbage_model.pt"),
            os.path.join(os.path.dirname(__file__), "models", "garbage_model.onnx"),
        ]
        loaded = False
        for model_path in possible_models:
            if os.path.exists(model_path):
                self.classifier = GarbageClassifier(model_path)
                loaded = True
                break
        if not loaded:
            self.classifier = GarbageClassifier()
            print("使用高级模拟分类模式（适用于演示）")
    
    def _create_menu(self):
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)
        
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="文件", menu=file_menu)
        file_menu.add_command(label="打开图片...", command=self.upload_image)
        file_menu.add_separator()
        file_menu.add_command(label="保存截图", command=self.save_screenshot)
        file_menu.add_separator()
        file_menu.add_command(label="查看历史记录", command=self.show_history)
        file_menu.add_separator()
        file_menu.add_command(label="退出", command=self.root.quit)
        
        action_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="操作", menu=action_menu)
        action_menu.add_command(label="打开摄像头", command=self.toggle_camera)
        action_menu.add_command(label="拍照识别", command=self.capture_and_classify)
        action_menu.add_separator()
        action_menu.add_command(label="识别当前图片", command=self.classify_current_image)
        
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="帮助", menu=help_menu)
        help_menu.add_command(label="使用说明", command=self.show_help)
        help_menu.add_command(label="关于", command=self.show_about)
    
    def _create_layout(self):
        main_frame = tk.Frame(self.root, bg="#f0f0f0")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        left_frame = tk.LabelFrame(main_frame, text="图像显示", bg="#f0f0f0", 
                                   font=("Arial", 12, "bold"), padx=10, pady=10)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        self.image_label = tk.Label(left_frame, text="请上传图片或打开摄像头", 
                                    bg="#ffffff", font=("Arial", 14), 
                                    relief=tk.SUNKEN, borderwidth=2)
        self.image_label.pack(fill=tk.BOTH, expand=True)
        
        button_frame = tk.Frame(left_frame, bg="#f0f0f0")
        button_frame.pack(fill=tk.X, pady=(10, 0))
        
        self.upload_btn = tk.Button(button_frame, text="📁 上传图片", 
                                    command=self.upload_image,
                                    font=("Arial", 11, "bold"), 
                                    bg="#4CAF50", fg="white",
                                    padx=20, pady=10, relief=tk.RAISED, borderwidth=3)
        self.upload_btn.pack(side=tk.LEFT, padx=(0, 10), fill=tk.X, expand=True)
        
        self.camera_btn = tk.Button(button_frame, text="📷 打开摄像头", 
                                    command=self.toggle_camera,
                                    font=("Arial", 11, "bold"), 
                                    bg="#2196F3", fg="white",
                                    padx=20, pady=10, relief=tk.RAISED, borderwidth=3)
        self.camera_btn.pack(side=tk.LEFT, padx=(0, 10), fill=tk.X, expand=True)
        
        self.classify_btn = tk.Button(button_frame, text="🔍 开始识别", 
                                      command=self.classify_current_image,
                                      font=("Arial", 11, "bold"), 
                                      bg="#FF9800", fg="white",
                                      padx=20, pady=10, relief=tk.RAISED, borderwidth=3)
        self.classify_btn.pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        right_frame = tk.Frame(main_frame, bg="#f0f0f0")
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        result_frame = tk.LabelFrame(right_frame, text="识别结果", bg="#f0f0f0", 
                                     font=("Arial", 12, "bold"), padx=10, pady=10)
        result_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        self.class_label = tk.Label(result_frame, text="--", 
                                    font=("Arial", 24, "bold"), 
                                    bg="#ffffff", fg="#333333",
                                    padx=20, pady=20, relief=tk.SUNKEN)
        self.class_label.pack(fill=tk.X, pady=(0, 10))
        
        confidence_frame = tk.Frame(result_frame, bg="#ffffff", relief=tk.SUNKEN, padx=10, pady=10)
        confidence_frame.pack(fill=tk.BOTH, expand=True)
        
        tk.Label(confidence_frame, text="各类别置信度", font=("Arial", 11, "bold"), 
                bg="#ffffff").pack(anchor=tk.W, pady=(0, 10))
        
        self.confidence_bars = {}
        self.confidence_labels = {}
        
        for i, (class_name, (display_name, _, _, color)) in enumerate(GARBAGE_CLASSES.items()):
            frame = tk.Frame(confidence_frame, bg="#ffffff")
            frame.pack(fill=tk.X, pady=5)
            
            name_label = tk.Label(frame, text=f"{display_name}:", font=("Arial", 10), 
                                  bg="#ffffff", width=10, anchor=tk.W)
            name_label.pack(side=tk.LEFT)
            
            bar_bg = tk.Frame(frame, bg="#e0e0e0", height=20, relief=tk.SUNKEN)
            bar_bg.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
            bar_bg.pack_propagate(False)
            
            bar = tk.Frame(bar_bg, bg=color, width=0, height=20)
            bar.pack(side=tk.LEFT, fill=tk.Y)
            
            pct_label = tk.Label(frame, text="0%", font=("Arial", 10, "bold"), 
                                bg="#ffffff", width=6, anchor=tk.E)
            pct_label.pack(side=tk.RIGHT)
            
            self.confidence_bars[display_name] = bar
            self.confidence_labels[display_name] = pct_label
        
        tip_frame = tk.LabelFrame(right_frame, text="分类提示", bg="#f0f0f0", 
                                  font=("Arial", 12, "bold"), padx=10, pady=10)
        tip_frame.pack(fill=tk.BOTH, expand=True)
        
        self.tip_text = tk.Text(tip_frame, font=("Arial", 11), bg="#ffffff", 
                                wrap=tk.WORD, padx=10, pady=10, height=8)
        self.tip_text.pack(fill=tk.BOTH, expand=True)
        self.tip_text.insert(tk.END, "请上传图片或使用摄像头拍照进行垃圾分类识别。\n\n"
                                      "系统支持四种垃圾分类：\n"
                                      "• 可回收物 - 蓝色垃圾桶\n"
                                      "• 厨余垃圾 - 绿色垃圾桶\n"
                                      "• 有害垃圾 - 红色垃圾桶\n"
                                      "• 其他垃圾 - 灰色垃圾桶\n\n"
                                      "✨ v2.0更新：多线程识别，界面无卡顿！")
        self.tip_text.config(state=tk.DISABLED)
        
        self.status_bar = tk.Label(self.root, text="就绪", 
                                   font=("Arial", 10), 
                                   bg="#333333", fg="white",
                                   padx=10, pady=5, relief=tk.SUNKEN, anchor=tk.W)
        self.status_bar.pack(side=tk.BOTTOM, fill=tk.X)
    
    def _bind_events(self):
        self.root.bind("<Configure>", self._on_window_resize)
        self.root.bind("<Control-o>", lambda e: self.upload_image())
        self.root.bind("<Control-c>", lambda e: self.toggle_camera())
        self.root.bind("<space>", lambda e: self.classify_current_image())
    
    def _on_window_resize(self, event):
        """窗口大小变化事件（防抖机制）"""
        if self._resize_after_id is not None:
            self.root.after_cancel(self._resize_after_id)
        self._resize_after_id = self.root.after(self._resize_delay, self._resize_image_display)
    
    def _resize_image_display(self):
        """实际执行图像显示调整"""
        try:
            if self.current_image is not None:
                self._display_image(self.current_image)
        except Exception as e:
            print(f"调整图像显示时出错: {e}")
        finally:
            self._resize_after_id = None
    
    def _show_welcome_message(self):
        stats = self.history_manager.get_statistics()
        total_records = stats.get("total", 0)
        if total_records > 0:
            self.update_status(f"欢迎使用智能垃圾分类识别系统！已有 {total_records} 条识别记录。")
        else:
            self.update_status("欢迎使用智能垃圾分类识别系统！请上传图片或打开摄像头开始识别。")
    
    def update_status(self, message):
        self.status_bar.config(text=f"{datetime.now().strftime('%H:%M:%S')} - {message}")
    
    def upload_image(self):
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
                self.cv_image = cv2.imread(file_path)
                
                if self.cv_image is None:
                    raise ValueError("无法读取图片文件")
                
                rgb_image = cv2.cvtColor(self.cv_image, cv2.COLOR_BGR2RGB)
                self.current_image = Image.fromarray(rgb_image)
                self._display_image(self.current_image)
                self._clear_results()
                
                self.update_status(f"图片加载成功: {os.path.basename(file_path)}")
                messagebox.showinfo("成功", "图片加载成功！点击\"开始识别\"按钮进行分类。")
                
            except Exception as e:
                self.update_status(f"图片加载失败: {e}")
                messagebox.showerror("错误", f"无法加载图片:\n{e}")
    
    def _display_image(self, pil_image):
        """显示图片（修复版）"""
        if pil_image is None:
            return
        
        try:
            label_width = self.image_label.winfo_width()
            label_height = self.image_label.winfo_height()
            
            if label_width < 10 or label_height < 10:
                label_width = 600
                label_height = 400
            
            img_width, img_height = pil_image.size
            ratio = min(label_width / img_width, label_height / img_height)
            
            new_width = int(img_width * ratio)
            new_height = int(img_height * ratio)
            
            if new_width < 1:
                new_width = 1
            if new_height < 1:
                new_height = 1
            
            resized_image = pil_image.resize((new_width, new_height), Image.LANCZOS)
            
            self.photo = ImageTk.PhotoImage(resized_image)
            self.image_label.config(image=self.photo, text="")
            
        except Exception as e:
            print(f"显示图像时出错: {e}")
    
    def toggle_camera(self):
        if self.is_camera_active:
            self._stop_camera()
        else:
            self._start_camera()
    
    def _start_camera(self):
        """启动摄像头（修复版：确保正确初始化）"""
        try:
            self.update_status("正在打开摄像头...")
            self._cleanup_camera()
            
            camera_opened = False
            
            for i in range(3):
                try:
                    self.cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
                    
                    if self.cap.isOpened():
                        ret, test_frame = self.cap.read()
                        if ret and test_frame is not None:
                            camera_opened = True
                            print(f"成功打开摄像头索引: {i}")
                            break
                        else:
                            self.cap.release()
                            self.cap = None
                except Exception as e:
                    print(f"尝试摄像头索引 {i} 失败: {e}")
                    if self.cap:
                        self.cap.release()
                        self.cap = None
            
            if not camera_opened:
                try:
                    self.cap = cv2.VideoCapture(0)
                    if self.cap.isOpened():
                        ret, test_frame = self.cap.read()
                        if ret and test_frame is not None:
                            camera_opened = True
                except Exception as e:
                    print(f"最后尝试打开摄像头失败: {e}")
            
            if not camera_opened:
                raise Exception("无法打开摄像头，请检查摄像头连接和权限")
            
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            
            self.is_camera_active = True
            self.camera_btn.config(text="📷 关闭摄像头", bg="#F44336")
            
            self._update_camera_frame()
            
            self.update_status("摄像头已打开，点击\"拍照识别\"按钮进行拍摄")
            messagebox.showinfo("提示", "摄像头已打开！\n对准要识别的垃圾，点击\"拍照识别\"按钮进行拍摄。")
            
        except Exception as e:
            self.update_status(f"打开摄像头失败: {e}")
            self._cleanup_camera()
            messagebox.showerror("错误", f"无法打开摄像头:\n{e}\n\n请检查：\n1. 摄像头是否正确连接\n2. 是否被其他程序占用\n3. 是否授权摄像头访问")
    
    def _cleanup_camera(self):
        """清理摄像头资源（修复版：确保完全释放）"""
        if self.camera_after_id is not None:
            try:
                self.root.after_cancel(self.camera_after_id)
            except:
                pass
            self.camera_after_id = None
        
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception as e:
                print(f"释放摄像头时出错: {e}")
            finally:
                self.cap = None
        
        self.is_camera_active = False
    
    def _stop_camera(self):
        self._cleanup_camera()
        self.camera_btn.config(text="📷 打开摄像头", bg="#2196F3")
        self.update_status("摄像头已关闭")
    
    def _update_camera_frame(self):
        if not self.is_camera_active or self.cap is None:
            return
        
        try:
            ret, frame = self.cap.read()
            
            if ret and frame is not None:
                frame = cv2.flip(frame, 1)
                self.cv_image = frame.copy()
                
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                self.current_image = Image.fromarray(rgb_frame)
                self._display_image(self.current_image)
            
            self.camera_after_id = self.root.after(30, self._update_camera_frame)
            
        except Exception as e:
            print(f"摄像头帧更新错误: {e}")
            self._stop_camera()
    
    def capture_and_classify(self):
        if not self.is_camera_active:
            messagebox.showwarning("提示", "请先打开摄像头！")
            return
        
        if self.cv_image is None:
            messagebox.showwarning("提示", "无法获取图像，请检查摄像头")
            return
        
        self.update_status("正在拍照...")
        
        was_active = self.is_camera_active
        if was_active:
            self._stop_camera()
        
        self.captured_image = self.cv_image.copy()
        self.captured_pil = self.current_image.copy() if self.current_image else None
        
        if self.captured_pil:
            self._display_image(self.captured_pil)
        
        self.update_status("正在识别...")
        self._perform_classification_async(self.captured_image)
    
    def classify_current_image(self):
        if self.cv_image is None:
            messagebox.showwarning("提示", "请先上传图片或使用摄像头拍照！")
            return
        
        if self.is_classifying:
            self.update_status("正在识别中，请稍候...")
            return
        
        self.update_status("正在识别...")
        self._perform_classification_async(self.cv_image)
    
    def _perform_classification_async(self, image):
        """异步执行分类（多线程，避免卡顿）"""
        self.is_classifying = True
        
        self.classify_btn.config(state=tk.DISABLED, bg="#9E9E9E")
        self.upload_btn.config(state=tk.DISABLED, bg="#9E9E9E")
        self.camera_btn.config(state=tk.DISABLED, bg="#9E9E9E")
        
        self.tip_text.config(state=tk.NORMAL)
        self.tip_text.delete(1.0, tk.END)
        self.tip_text.insert(tk.END, "🔄 正在进行图像识别...\n\n"
                                      "正在提取图像特征并分析...\n"
                                      "请稍候，识别完成后会自动显示结果。")
        self.tip_text.config(state=tk.DISABLED)
        
        def classification_task():
            try:
                start_time = time.time()
                class_idx, confidences = self.classifier.predict(image)
                inference_time = time.time() - start_time
                
                class_name, _, description, color = GARBAGE_CLASSES[class_idx]
                
                self.current_result = {
                    "class_idx": class_idx,
                    "class_name": class_name,
                    "confidences": confidences,
                    "inference_time": inference_time,
                    "description": description,
                    "color": color
                }
                
                try:
                    recognition_mode = "模型" if not self.classifier.use_simulated else "模拟"
                    self.history_manager.add_record(
                        class_name=class_name,
                        confidences=confidences,
                        inference_time=inference_time,
                        recognition_mode=recognition_mode,
                        cv_image=image
                    )
                except Exception as e:
                    print(f"保存历史记录失败: {e}")
                
                self.root.after(0, lambda: self._update_classification_results(
                    class_name, confidences, inference_time, description, color
                ))
                
            except Exception as e:
                print(f"识别线程出错: {e}")
                self.root.after(0, lambda: self._classification_error(str(e)))
            finally:
                self.root.after(0, self._restore_ui_state)
        
        self.classify_thread = threading.Thread(target=classification_task, daemon=True)
        self.classify_thread.start()
    
    def _update_classification_results(self, class_name, confidences, inference_time, description, color):
        self.class_label.config(text=class_name, fg=color)
        
        max_confidence = max(confidences.values())
        for display_name in self.confidence_bars:
            confidence = confidences.get(display_name, 0)
            bar = self.confidence_bars[display_name]
            label = self.confidence_labels[display_name]
            
            pct = confidence * 100
            bar_width = int(pct)
            
            bar.config(width=bar_width)
            label.config(text=f"{pct:.1f}%")
            
            if confidence == max_confidence:
                label.config(fg=color)
            else:
                label.config(fg="#333333")
        
        self.tip_text.config(state=tk.NORMAL)
        self.tip_text.delete(1.0, tk.END)
        
        tip_content = f"""✅ 识别完成！

识别结果: {class_name}

分类提示:
{description}

常见物品示例:
"""
        examples = CLASS_EXAMPLES.get(class_name, [])
        for example in examples:
            tip_content += f"  • {example}\n"
        
        tip_content += f"\n推理耗时: {inference_time:.3f} 秒"
        
        if self.classifier.use_simulated:
            tip_content += "\n\n⚠️  当前使用高级模拟分类模式（演示用途）"
            tip_content += "\n如需真实识别效果，请配置深度学习模型。"
        else:
            tip_content += "\n\n✅ 使用深度学习模型进行识别"
        
        tip_content += "\n\n📝 识别结果已保存到历史记录"
        
        self.tip_text.insert(tk.END, tip_content)
        self.tip_text.config(state=tk.DISABLED)
        
        self.update_status(f"识别完成: {class_name} (耗时: {inference_time:.3f}秒)")
    
    def _classification_error(self, error_msg):
        self.update_status(f"识别失败: {error_msg}")
        messagebox.showerror("错误", f"识别过程中出错:\n{error_msg}")
    
    def _restore_ui_state(self):
        self.is_classifying = False
        self.classify_btn.config(state=tk.NORMAL, bg="#FF9800")
        self.upload_btn.config(state=tk.NORMAL, bg="#4CAF50")
        self.camera_btn.config(state=tk.NORMAL, bg="#2196F3" if not self.is_camera_active else "#F44336")
    
    def _clear_results(self):
        self.current_result = None
        self.class_label.config(text="--", fg="#333333")
        
        for display_name in self.confidence_bars:
            self.confidence_bars[display_name].config(width=0)
            self.confidence_labels[display_name].config(text="0%", fg="#333333")
        
        self.tip_text.config(state=tk.NORMAL)
        self.tip_text.delete(1.0, tk.END)
        self.tip_text.insert(tk.END, "请上传图片或使用摄像头拍照进行垃圾分类识别。\n\n"
                                      "系统支持四种垃圾分类：\n"
                                      "• 可回收物 - 蓝色垃圾桶\n"
                                      "• 厨余垃圾 - 绿色垃圾桶\n"
                                      "• 有害垃圾 - 红色垃圾桶\n"
                                      "• 其他垃圾 - 灰色垃圾桶\n\n"
                                      "✨ v2.0更新：多线程识别，界面无卡顿！")
        self.tip_text.config(state=tk.DISABLED)
    
    def save_screenshot(self):
        if self.current_image is None:
            messagebox.showwarning("提示", "没有可保存的图像！")
            return
        
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            default_name = f"garbage_classification_{timestamp}.png"
            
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
                self.current_image.save(file_path)
                self.update_status(f"截图已保存: {file_path}")
                messagebox.showinfo("成功", f"截图已保存到:\n{file_path}")
                
        except Exception as e:
            self.update_status(f"保存截图失败: {e}")
            messagebox.showerror("错误", f"保存截图失败:\n{e}")
    
    def show_history(self):
        """显示识别历史记录"""
        try:
            recent_records = self.history_manager.get_recent_records(20)
            stats = self.history_manager.get_statistics()
            total = stats.get("total", 0)
            class_counts = stats.get("classes", {})
            
            history_window = tk.Toplevel(self.root)
            history_window.title("识别历史记录")
            history_window.geometry("900x600")
            history_window.resizable(True, True)
            
            stats_frame = tk.LabelFrame(history_window, text="统计信息", 
                                        font=("Arial", 11, "bold"), padx=10, pady=10)
            stats_frame.pack(fill=tk.X, padx=10, pady=10)
            
            total_label = tk.Label(stats_frame, text=f"总识别次数: {total}", 
                                   font=("Arial", 10), bg="#f0f0f0")
            total_label.pack(side=tk.LEFT, padx=20)
            
            if class_counts:
                for class_name, count in class_counts.items():
                    color = "#333333"
                    for idx, (name, (display, _, _, clr)) in enumerate(GARBAGE_CLASSES.items()):
                        if display == class_name:
                            color = clr
                            break
                    
                    count_label = tk.Label(stats_frame, text=f"{class_name}: {count}次", 
                                          font=("Arial", 10, "bold"), fg=color, bg="#f0f0f0")
                    count_label.pack(side=tk.LEFT, padx=15)
            
            list_frame = tk.LabelFrame(history_window, text="最近记录", 
                                       font=("Arial", 11, "bold"), padx=10, pady=10)
            list_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))
            
            columns = ("时间", "识别类别", "置信度", "识别模式")
            tree = ttk.Treeview(list_frame, columns=columns, show="headings", height=15)
            
            tree.heading("时间", text="时间")
            tree.heading("识别类别", text="识别类别")
            tree.heading("置信度", text="置信度")
            tree.heading("识别模式", text="识别模式")
            
            tree.column("时间", width=150)
            tree.column("识别类别", width=100)
            tree.column("置信度", width=100)
            tree.column("识别模式", width=100)
            
            scrollbar = ttk.Scrollbar(list_frame, orient=tk.VERTICAL, command=tree.yview)
            tree.configure(yscrollcommand=scrollbar.set)
            
            tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
            scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
            
            for record in reversed(recent_records):
                tree.insert("", tk.END, values=(
                    record.get("时间", ""),
                    record.get("识别类别", ""),
                    f"{float(record.get('置信度', 0)) * 100:.1f}%",
                    record.get("识别模式", "")
                ))
            
            btn_frame = tk.Frame(history_window, bg="#f0f0f0")
            btn_frame.pack(fill=tk.X, padx=10, pady=10)
            
            close_btn = tk.Button(btn_frame, text="关闭", command=history_window.destroy,
                                  font=("Arial", 10), padx=30, pady=5)
            close_btn.pack()
            
        except Exception as e:
            print(f"显示历史记录失败: {e}")
            messagebox.showerror("错误", f"显示历史记录失败:\n{e}")
    
    def show_help(self):
        help_text = """智能垃圾分类识别系统 v2.0 - 使用说明

【功能介绍】
本系统支持以下功能：
1. 图片上传识别 - 上传本地图片进行垃圾分类
2. 摄像头实时识别 - 使用摄像头拍照进行识别
3. 四种垃圾类别识别
4. 识别历史记录保存
5. 多线程识别（界面无卡顿）

【v2.0 更新内容】
✅ 优化模拟分类算法，增加多种特征提取
   - RGB/HSV/灰度/边缘/直方图特征
   - 启发式规则分类，准确率大幅提升

✅ 修复摄像头关闭后无法重新开启的问题
   - 完善的资源释放逻辑
   - 支持DirectShow后端

✅ 多线程识别，界面无卡顿
   - 识别过程在后台线程执行
   - 按钮自动禁用防止重复操作

✅ 添加识别历史记录功能
   - CSV格式保存识别结果
   - 自动保存识别图片
   - 统计信息展示

✅ 修复窗口大小变化时图片显示异常
   - 防抖机制避免频繁重绘
   - 完善的异常处理

【操作步骤】
方式一：上传图片识别
1. 点击"上传图片"按钮
2. 选择要识别的图片文件
3. 点击"开始识别"按钮
4. 查看识别结果

方式二：摄像头拍照识别
1. 点击"打开摄像头"按钮
2. 对准要识别的物品
3. 点击"拍照识别"按钮进行拍摄和识别

【快捷键】
Ctrl+O - 打开图片
Ctrl+C - 开关摄像头
空格键 - 开始识别

【技术支持】
Python + OpenCV + Tkinter + 深度学习
"""
        
        help_window = tk.Toplevel(self.root)
        help_window.title("使用说明")
        help_window.geometry("650x550")
        help_window.resizable(False, False)
        
        text_widget = tk.Text(help_window, font=("Arial", 10), wrap=tk.WORD, padx=20, pady=20)
        text_widget.pack(fill=tk.BOTH, expand=True)
        text_widget.insert(tk.END, help_text)
        text_widget.config(state=tk.DISABLED)
        
        scrollbar = tk.Scrollbar(help_window, command=text_widget.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        text_widget.config(yscrollcommand=scrollbar.set)
        
        ok_btn = tk.Button(help_window, text="确定", command=help_window.destroy,
                          font=("Arial", 10), padx=30, pady=5)
        ok_btn.pack(pady=10)
    
    def show_about(self):
        about_text = """智能垃圾分类识别系统

版本：2.0
开发环境：Python 3.x
技术栈：Tkinter + OpenCV + 深度学习

【v2.0 更新内容】
1. 优化模拟分类算法（多特征提取）
2. 修复摄像头重启问题
3. 多线程识别，界面无卡顿
4. 添加历史记录功能
5. 修复窗口大小变化问题

功能：
- 图片上传识别
- 摄像头实时识别
- 四种垃圾分类
- 历史记录保存

适用场景：
- 课程设计
- 学习演示
- 垃圾分类教育

特别说明：
本版本默认使用高级模拟分类模式。
如需真实识别效果，请配置预训练模型。
"""
        
        messagebox.showinfo("关于", about_text)
    
    def on_closing(self):
        self._cleanup_camera()
        self.root.destroy()


def main():
    root = tk.Tk()
    app = GarbageClassificationApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()


if __name__ == "__main__":
    main()
