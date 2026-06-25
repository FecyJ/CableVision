import cv2
from .config import Config
from .detector import YOLODetector
from .geometry import GeometryProcessor
from .pose import PoseEstimator
from .visualize import Visualizer
from .utils import ScrewObject, get_rotation
import numpy as np

class CableVision:
    def __init__(self, config_path='./config.yaml', visualize: bool=False, camera_params=None):
        # 加载配置
        self.cfg = Config(config_path)
        # 加载相机内参
        self.camera_params = camera_params if camera_params != None else self.cfg.camera_params
        # 加载深度信息参数
        self.depth_params = self.cfg.depth_params
        # 初始化YOLO检测器
        self.detector = YOLODetector(model_path=self.cfg.model_weight,
                                     conf_threshold=self.cfg.algorithm_params.get('conf_threshold', 0.25),
                                     camera_params=self.camera_params,
                                     depth_params=self.depth_params)
        # 初始化姿态估计器
        self.pose_estimator = PoseEstimator(
            camera_params=self.camera_params,
            algorithm_params=self.cfg.algorithm_params,
            depth_params=self.depth_params
        )
        # 初始化可视化器
        if self.visualize:
            self.visualizer = Visualizer()

    def run(self, color_img: np.ndarray, depth_img: np.ndarray = None) -> list[ScrewObject]:
        """
        对输入的彩色图和深度图进行螺丝检测与中心点、姿态估计
        :param color_img: 彩色图 (numpy array)
        :param depth_img: 深度图 (numpy array)
        :return: 螺丝对象列表，包含检测结果和姿态信息
        """
        # 1. 检测螺丝
        results = self.detector.predict(color_img, depth_img)

        # 2. 计算中心点和姿态
        for obj in results:
            # 平面中心点计算
            obj.center_2d = GeometryProcessor.getCenter(obj.mask)
            
            # 姿态估计
            if depth_img is not None:
                angle, normal, center_3d = self.pose_estimator.calculate_pose(depth_img, obj.mask, obj.center_2d)
                obj.tilt_angle = angle
                obj.normal_vector = normal
                obj.center_3d = center_3d
                # 接近直视且距离较近时，计算旋转角
                if angle is not None and angle <= 45 and obj.center_3d is not None and obj.center_3d[2] <= 0.4:
                    obj.rotation_angle, obj.rotated_rect = get_rotation(obj.contours)
        # 将结果按照中心点位置从左到右排序
        results.sort(key=lambda obj: obj.center_2d[0])

        return results

    def visualize(self, image: np.ndarray, results, target_idx=0, show=False) -> np.ndarray:
        """
        可视化检测和姿态估计结果
        :param image: 彩色图 (numpy array)
        :param results: run() 方法的输出结果
        :param target_idx: 选中的目标索引
        :param show: 是否显示图像
        :return: 可视化后的图像 (numpy array)
        """
        canvas = image.copy()
        self.visualizer.prepare_layout(canvas.shape, results)
        for obj in results:
            canvas = self.visualizer.draw_object(canvas, obj)
        
        if len(results) > 0 and target_idx != -1:
            target_obj = results[target_idx]
            self.visualizer.draw_selection_effect(canvas, target_obj)

        self.visualizer.draw_screen_center(canvas)
        
        if show:
            cv2.imshow("Detection and Pose Estimation", canvas)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return canvas