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


def preprocess_depth_for_normals(depth_raw, is_meters=False):
    """
    专为提取法向量/梯度设计的深度图前置清洗函数。
    它能在极其平滑物体表面的同时，像手术刀一样保留真实的物理边缘断层。
    
    参数:
        depth_raw: 原始的高精度深度图 (可以是真机读出的 uint16，或仿真读出的 float32)
        is_meters: 你的深度单位是否为“米”。
                仿真 EXR 通常是米 (范围 0.3 ~ 1.5)，
                真机相机通常是毫米 (范围 300 ~ 1500)。
    返回:
        depth_cleaned: 洗干净的 float32 深度图，可直接送入 Sobel 算子求导
    """
    # 1. 强制转换为高精度 float32
    depth_float = depth_raw.astype(np.float32)

    # ==========================================
    # 🩹 [核心修复] 前景偏向型空洞修补 (Edge Hole Filling)
    # 作用：让螺栓的有效深度向外扩张，填补边缘的黑色盲区
    # ==========================================
    # 步骤 A：把真正的盲区 (0) 临时设为一个极其巨大的无穷大值
    INFINITY_DEPTH = 65535.0
    hole_mask = (depth_float == 0)
    depth_no_zeros = depth_float.copy()
    depth_no_zeros[hole_mask] = INFINITY_DEPTH

    # 步骤 B：使用最小值滤波 (腐蚀)。
    # 因为螺栓深度小(如 500)，背景大(如 800)，黑洞是无穷大(65535)。
    # 最小值滤波会迫使螺栓的边缘数据向无穷大区域(黑洞)扩张！
    # kernel 的大小决定了向外填补的像素宽度，3x3 或 5x5 通常最佳
    kernel_fill = np.ones((3, 3), np.uint8)
    eroded_depth = cv2.erode(depth_no_zeros, kernel_fill)

    # 步骤 C：只把原本是 0 的地方，替换为扩张过来的有效值
    depth_float = np.where(hole_mask, eroded_depth, depth_float)

    # 步骤 D：如果黑洞太大没填满，剩下的部分依然是 65535，把它们还原为 0
    depth_float[depth_float == INFINITY_DEPTH] = 0

    # ⚠️ 【极其重要】：因为我们强行填补了边缘，之前那个用来防御 0 值的 zero_mask 
    # 现在要以填补后的 depth_float 为准重新计算！
    zero_mask = (depth_float == 0)

    # 2. 中值滤波：最擅长拔除像“芝麻”一样的孤立飞点
    # 注意：OpenCV 中 float32 的中值滤波核只能是 3 或 5
    depth_cleaned = cv2.medianBlur(depth_float, 3)

    # 3. 形态学闭运算：专治金属反光造成的“细小黑洞/裂缝”
    kernel_close = np.ones((3, 3), np.uint8)
    depth_cleaned = cv2.morphologyEx(depth_cleaned, cv2.MORPH_CLOSE, kernel_close)

    # 4. 双边滤波 (Bilateral Filter)：核心魔法
    # 它的 sigmaColor 具有极其严格的物理意义：代表“深度差超过多少就不再平滑”
    # 如果是毫米，20 代表深度差小于 20mm 的微小起伏会被熨平；
    # 如果是米，20 代表 20 米！这会导致全图糊掉。所以单位不同，阈值必须不同！
    sigma_color = 0.02 if is_meters else 20.0  # 20毫米 或 0.02米
    
    depth_cleaned = cv2.bilateralFilter(
        depth_cleaned, 
        d=5,                 # 像素邻域直径
        sigmaColor=sigma_color, 
        sigmaSpace=10.0      # 坐标空间距离阈值
    )

    # 5. 还原零值防御：把原本是盲区的地方重新斩断为 0，防止出现幽灵斜坡干扰法向量
    # depth_cleaned[zero_mask] = 0

    return depth_cleaned