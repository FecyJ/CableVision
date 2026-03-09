from ultralytics import YOLO
import cv2
import numpy as np
from .utils import enable_opencv_exr, ScrewObject, preprocessing_mask, preprocess_depth_for_normals

class YOLODetector:
    def __init__(self, model_path: str, conf_threshold: float, camera_params, depth_params):
        """
        初始化YOLO检测器
        :param model_path: YOLO模型权重文件路径
        :param conf_threshold: 置信度阈值，低于此值的检测结果将被过滤掉
        """
        enable_opencv_exr()
        self.model = YOLO(model_path, task='segment')
        self.conf_threshold = conf_threshold
        self.camera_params = camera_params
        self.depth_params = depth_params

    def predict(self, color_img, depth_img=None) -> list[ScrewObject]:
        """
        对输入图像进行检测
        :param color_img: 输入图像 (numpy array)
        :param depth_img: 输入深度图 (numpy array, 单通道)，如果不传则按纯 RGB 处理
        :param target_size: (H, W) 用于对齐 mask 尺寸，如果不传则用原图尺寸
        :return: 检测到的螺丝对象列表
        """
        # 分辨率统一化后的尺寸
        img_h,img_w = color_img.shape[:2]
        # print(img_h,img_w)
        
        # RGB-D 融合
        img_4ch = self.assemble_rgbd(color_img, depth_img)
        
        # 推理
        results = self.model.predict(source=img_4ch, conf=self.conf_threshold, verbose=False)
        result = results[0]

        screw_objects = []

        if result.masks is None:
            return screw_objects  # 如果没有检测到掩膜，返回空列表

        # boxes.data: [x1, y1, x2, y2, conf, cls]
        for i,box in enumerate(result.boxes):
            mask = result.masks.data[i]
            mask = preprocessing_mask(mask, (img_h, img_w))
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            screw = ScrewObject(
                id=i,
                class_id=int(box.cls.item()),
                label=self.model.names[int(box.cls.item())],
                bbox=box.xyxy.cpu().numpy().flatten().tolist(),
                mask=mask,
                contours=contours,
                score=float(box.conf.item())
            )
            screw_objects.append(screw)
        return screw_objects
    
    def assemble_rgbd(self, color_img, depth_img):
        # 深度全图法向量化
        depth_normalized = self.normalize_depth(depth_img)
        # 提取 RGB
        b, g, r = cv2.split(color_img)
        # 深度图拼接到 4 通道里
        img_4ch = np.dstack((depth_normalized, b, g, r))
        return img_4ch
    
    def normalize_depth(self, depth_raw):
        channel = self.depth_params['depth_channel']
        depth_scale = self.depth_params['depth_scale']
        depth_min = self.depth_params['depth_min'] * depth_scale
        depth_max = self.depth_params['depth_max'] * depth_scale
        
        # 提取单通道
        if len(depth_raw.shape) == 3:
            depth_raw = depth_raw[:, :, channel if channel == 4 else 2 - channel]
        else:
            depth_raw = depth_raw[:, :]

        # 3. 找到工作空间内的有效掩码
        valid_mask = (depth_raw >= depth_min) & (depth_raw <= depth_max) & (depth_raw != 0)
        
        # 将背景和盲区的深度设为 0，防止干扰后续的梯度计算
        depth_clean = depth_raw.copy()
        depth_clean[~valid_mask] = 0

        # 滤波处理
        depth_clean = preprocess_depth_for_normals(depth_clean, False)

        # ==========================================
        # 📐 全图法向量计算 (提取 Z 轴几何特征)
        # ==========================================
        # 1. 计算 X 和 Y 方向的偏导数 (物理斜率)
        dzdx = cv2.Sobel(depth_clean, cv2.CV_32F, 1, 0, ksize=3)
        dzdy = cv2.Sobel(depth_clean, cv2.CV_32F, 0, 1, ksize=3)
        
        # 剔除无效区域的乱码梯度
        dzdx[~valid_mask] = 0
        dzdy[~valid_mask] = 0

        # 2. 计算法向量的模长: norm = sqrt(dx^2 + dy^2 + 1)
        norm = np.sqrt(dzdx**2 + dzdy**2 + 1.0)
        
        # 3. 提取法向量的 Z 轴分量: Nz = 1 / norm
        # 越平坦的地方 Nz 越接近 1，边缘越陡峭的地方 Nz 越接近 0
        nz = 1.0 / norm
        
        # 4. 完美无损映射到 [0, 255] 的 uint8 范围
        nz_uint8 = (nz * 255.0).astype(np.uint8)
        
        # 5. 将盲区和背景设为 0 (纯黑)
        nz_uint8[~valid_mask] = 0

        # # 计算 X 和 Y 分量
        # nx = -dzdx / norm
        # ny = -dzdy / norm
        
        # # 将 [-1, 1] 映射到 [0, 255]
        # normal_b = ((nx + 1.0) * 127.5).astype(np.uint8)
        # normal_g = ((ny + 1.0) * 127.5).astype(np.uint8)
        # normal_r = nz_uint8  # Z 分量已经是 0~255 了
        
        # # 组装彩色法向量图并把背景涂黑
        # normal_rgb = np.dstack((normal_b, normal_g, normal_r))
        # normal_rgb[~valid_mask] = [0, 0, 0]
        
        # return normal_rgb
        return nz_uint8
        