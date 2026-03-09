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
        
        # 1. 提取单通道
        if len(depth_raw.shape) == 3:
            depth_raw = depth_raw[:, :, channel if channel == 4 else 2 - channel]
        else:
            depth_raw = depth_raw[:, :]

        # 2. 粗略剔除背景干扰 (非常重要)
        # 在送去清洗前，先把明显大于工作空间的背景设为 0，防止背景被当成有效边缘去填补
        depth_clean = depth_raw.copy()
        depth_clean[(depth_clean > depth_max) | (depth_clean < depth_min)] = 0

        # ==========================================
        # 🧼 底层深度清洗与修补 (必须在算 Mask 和梯度之前！)
        # ==========================================
        # 此时调用清洗函数，内部的“前景偏向型空洞修补”会让螺栓边缘精准扩张，吃掉黑洞
        # 注意：如果是真机，这里通常传入 is_meters=False
        depth_clean = preprocess_depth_for_normals(depth_clean, False)

        # ==========================================
        # 🎯 重新计算掩码 (基于清洗且定型后的深度图)
        # ==========================================
        # 因为修补填满了一些 0 值，此时的有效区域比修补前更大了，必须重新算！
        valid_mask = (depth_clean >= depth_min) & (depth_clean <= depth_max) & (depth_clean != 0)
        
        # 将漏网之鱼彻底清零
        depth_clean[~valid_mask] = 0

        # ==========================================
        # 🛡️ 边缘梯度免疫 (Edge Gradient Immunity)
        # ==========================================
        # 此时对最精准的 valid_mask 向内腐蚀，生成安全计算区
        kernel_erode = np.ones((5, 5), np.uint8)
        safe_mask = cv2.erode(valid_mask.astype(np.uint8), kernel_erode) > 0

        # ==========================================
        # 📐 全图法向量计算 (提取 XYZ 轴几何特征)
        # ==========================================
        # 1. 计算 X 和 Y 方向的偏导数
        dzdx = cv2.Sobel(depth_clean, cv2.CV_32F, 1, 0, ksize=3)
        dzdy = cv2.Sobel(depth_clean, cv2.CV_32F, 0, 1, ksize=3)
        
        # 2. 【极其关键】使用 safe_mask 清理悬崖边缘的狂野梯度
        dzdx[~safe_mask] = 0
        dzdy[~safe_mask] = 0

        # 3. 计算法向量的模长: norm = sqrt(dx^2 + dy^2 + 1)
        norm = np.sqrt(dzdx**2 + dzdy**2 + 1.0)
        
        # 4. 提取法向量 XYZ 分量并做无损映射
        nx = -dzdx / norm
        ny = -dzdy / norm
        nz = 1.0 / norm

        nz_enhanced, nz_std_debug = self.nz_enhance(dzdx, dzdy, valid_mask, nz)
        
        # 映射到 0 ~ 255 (uint8)
        normal_b = ((nx + 1.0) * 127.5).astype(np.uint8)
        normal_g = ((ny + 1.0) * 127.5).astype(np.uint8)
        normal_r = (nz_enhanced * 255.0).astype(np.uint8) 
        
        # 5. 组装彩色法向量图
        normal_rgb = np.dstack((normal_r, normal_r, normal_r))
        
        # 6. 背景严格涂黑
        normal_rgb[~valid_mask] = [0, 0, 0]
        
        return normal_rgb, nz_std_debug
    
    def nz_enhance(self, valid_mask, nz):
        '''
        增强 Z 通道特征
        '''
        # 🌟 新增：在求方差前，抹平微观高频抖动
        # 使用 3x3 模糊，熨平单像素的台阶横跳
        nz = cv2.blur(nz, (3, 3))

        # 🌟 【改善 1 进阶：基于“平整度”的自适应静默】
        # 物理逻辑：方差越小越平整 (哪怕它是斜的)
        # ==========================================
        # 步骤 A：计算 5x5 邻域内的局部均值 (Local Mean)
        local_mean = cv2.blur(nz, (5, 5))
        
        # 步骤 B：计算 5x5 邻域内的局部标准差 (Local Std Dev)
        # 公式：std = sqrt( E(X^2) - (E(X))^2 )
        local_sq_mean = cv2.blur(nz**2, (5, 5))
        local_std = np.sqrt(np.maximum(local_sq_mean - local_mean**2, 0))

        # 步骤 C：定义“平整度”阈值 (FLATNESS_THRESHOLD)
        # 值越小，判定的条件越苛刻。通常 0.02 ~ 0.05 之间能完美区分“微小噪点”和“真实边缘”
        FLATNESS_THRESHOLD = 0.05 

        # 步骤 D：核心魔法（智能分支）
        # 如果局部标准差小于阈值（说明是平滑的桌面或斜面），强制使用平滑的局部均值；
        # 如果局部标准差大于阈值（说明是螺纹或螺母边缘），保留原始的锐利像素！
        nz_clean = np.where(local_std < FLATNESS_THRESHOLD, local_mean, nz)

        # 生成 std 映射图作为调试：把 local_std 线性归一化到 [0,255]
        nz_std_mapped = cv2.normalize(local_std, None, 0, 255, cv2.NORM_MINMAX)
        nz_std_mapped = nz_std_mapped.astype(np.uint8)

        # 改善 2：非线性对比度增强
        # 将 nz 进行幂次运算，可以让接近 1 的值保持在 1 附近，让稍微小一点的值迅速掉向 0
        nz_enhanced = np.power(nz_clean, 4) 
        
        # 或者使用更直接的截断拉伸：把 0.3~0.9 的范围拉伸到 0~1
        # nz_enhanced = np.clip((nz - 0.3) / 0.6, 0.0, 1.0)
        
        # 映射到 uint8 范围
        nz_uint8 = (nz_enhanced * 255.0).astype(np.uint8)

        # 改善 3：平滑底噪与边缘清理
        # 使用 3x3 的中值滤波，极其有效地拔除画面上残存的零星“黑芝麻”噪点，同时不破坏边缘
        nz_uint8 = cv2.medianBlur(nz_uint8, 3)
        
        # 强行把画面最外圈 (比如 5 个像素的边框) 设为纯白(255)或纯黑(0)，防止边缘乱码干扰网络
        border_size = 5
        nz_uint8[:border_size, :] = 255
        nz_uint8[-border_size:, :] = 255
        nz_uint8[:, :border_size] = 255
        nz_uint8[:, -border_size:] = 255
        
        # 最后涂黑真正的物理盲区
        nz_uint8[~valid_mask] = 0
        
        # 将 std map 转换为 3 通道 RGB 用于调试显示
        nz_std_rgb = np.dstack((nz_std_mapped, nz_std_mapped, nz_std_mapped))

        return nz_uint8, nz_std_rgb