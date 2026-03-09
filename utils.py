import os
import cv2
from matplotlib import contour
import numpy as np
from dataclasses import dataclass
from typing import Optional

def enable_opencv_exr():
    os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

@dataclass
class ScrewObject:
    id: int
    class_id: int
    label: str
    bbox: list  # [x1, y1, x2, y2]
    mask: np.ndarray  # 二值掩膜
    score: float  # 置信度

    contours: Optional[list] = None  # 轮廓点列表
    center_2d: Optional[tuple[float, float]] = None  # 中心点平面坐标 (x, y)
    center_3d: Optional[tuple[float, float, float]] = None  # 中心点空间坐标 (X, Y, Z)
    tilt_angle: Optional[float] = None  # 倾角，单位：度
    normal_vector: Optional[np.ndarray] = None  # 法向量 [x, y, z]

def preprocessing_mask(mask: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:
    """
    预处理掩膜以匹配目标尺寸
    :param mask: 输入掩膜 (numpy array)
    :param target_size: 目标尺寸 (H, W)
    :return: 调整后的掩膜
    """
    if mask.shape[0:2] != target_size:
        # 调整掩膜尺寸
        mask = cv2.resize(mask.astype(np.uint8), (target_size[1], target_size[0]), interpolation=cv2.INTER_NEAREST)
    # 转为二值掩膜 (0 和 255)
    mask = (mask.cpu().numpy().astype(np.uint8)) * 255 if len(mask.shape) == 2 else (mask.cpu().numpy().astype(np.uint8))[:, :, 0] * 255
    return mask