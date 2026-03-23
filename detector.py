from ultralytics import YOLO
import cv2
import numpy as np
from .utils import enable_opencv_exr, ScrewObject, preprocessing_mask

class YOLODetector:
    def __init__(self, model_path: str, conf_threshold: float, camera_params, depth_params):
        """
        初始化YOLO检测器
        :param model_path: YOLO模型权重文件路径
        :param conf_threshold: 置信度阈值，低于此值的检测结果将被过滤掉
        """
        enable_opencv_exr()
        self.model = YOLO(model_path)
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
        # img_4ch = self.assemble_rgbd(color_img, depth_img)
        
        # 推理
        results = self.model.predict(source=color_img, conf=self.conf_threshold, verbose=False)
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
    