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
    rotation_angle: Optional[float] = None  # 旋转角，单位：度
    rotated_rect: Optional[tuple[tuple[float, float], tuple[float, float], float]] = None  # cv2.minAreaRect 结果
    normal_vector: Optional[np.ndarray] = None  # 法向量 [x, y, z]


def preprocessing_mask(mask: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:
    """
    预处理掩膜以匹配目标尺寸
    :param mask: 输入掩膜 (torch.Tensor 或 numpy array)
    :param target_size: 目标尺寸 (H, W)
    :return: 调整后的掩膜
    """
    if mask is None:
        return None

    # 先统一转成 numpy，兼容 torch.Tensor / numpy.ndarray
    if hasattr(mask, "detach"):
        mask = mask.detach()
    if hasattr(mask, "cpu"):
        mask = mask.cpu().numpy()
    else:
        mask = np.asarray(mask)

    # 常见形状兼容: (H, W), (1, H, W), (H, W, 1)
    if mask.ndim == 3:
        if mask.shape[0] == 1:
            mask = mask[0]
        elif mask.shape[-1] == 1:
            mask = mask[:, :, 0]

    # 先转二值 0/1，后续 resize 用最近邻避免边界污染
    mask = (mask > 0.5).astype(np.uint8)

    if mask.shape[0:2] != target_size:
        mask = cv2.resize(mask, (target_size[1], target_size[0]), interpolation=cv2.INTER_NEAREST)
        mask = (mask > 0).astype(np.uint8)

    # 转为 OpenCV 常用二值掩膜 (0 / 255)
    return mask * 255


def get_rotation(contours):
    if not contours:
        return None, None

    c = max(contours, key=cv2.contourArea)
    if c is None or len(c) < 3:
        return None, None

    # 获取最小外接矩形
    rect = cv2.minAreaRect(c)
    angle = rect[2]
    width, height = rect[1]

    # 规整化角度 (让角度对齐到六边形的长边/短边逻辑)
    if width < height:
        angle += 90.0

    # 六角螺栓的 60 度对称性
    return angle % 60.0, rect
