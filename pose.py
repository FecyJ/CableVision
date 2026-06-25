import cv2
import numpy as np
import open3d as o3d
import os
# 强制禁用 Wayland，使用 X11 兼容模式
os.environ["WAYLAND_DISPLAY"] = ""
os.environ["QT_QPA_PLATFORM"] = "xcb"

class PoseEstimator:
    def __init__(self, camera_params, algorithm_params, depth_params):
        # 保存参数，不再需要构建 o3d.camera.PinholeCameraIntrinsic 对象
        # 因为我们会用更快的 NumPy 手动投影
        self.fx = camera_params['fx']
        self.fy = camera_params['fy']
        self.cx = camera_params['cx']
        self.cy = camera_params['cy']
        
        self.depth_scale = depth_params.get('depth_scale', 1.0)
        channel = depth_params.get('depth_channel', 0)
        self.channel_index = channel if channel == 4 else 2 - channel 

        # 算法参数
        self.ransac_dist = algorithm_params.get('ransac_dist', 0.002)
        self.ransac_n = algorithm_params.get('ransac_n', 3)
        self.num_iterations = algorithm_params.get('num_iterations', 1000)
        # 新增：体素大小，用于降采样 (单位：米)
        self.voxel_size = algorithm_params.get('voxel_size', 0.005) 

    def calculate_pose(self, depth_img, mask, center_2d):
        """
        精度与性能双重优化版：加入抗边缘溢出与飞点滤除
        """
        # 1. [核心修复] 掩膜腐蚀 (Mask Erosion)
        # 目的：去掉 YOLO 掩膜边缘 2-3 个像素，防止包含平坦的背景点和边缘飞点
        kernel = np.ones((3, 3), np.uint8)
        # 迭代次数根据你的目标大小调整，目标越小 iterations 越少
        eroded_mask = cv2.erode(mask.astype(np.uint8), kernel, iterations=2) 
        
        y_indices, x_indices = np.where(eroded_mask > 0)
        
        if len(y_indices) < 20:
            print("Warning: 腐蚀后掩膜区域太小，退化为原始掩膜")
            # 如果螺丝实在太小，腐蚀没了，就退回到原掩膜
            y_indices, x_indices = np.where(mask > 0)
            if len(y_indices) < 20:
                return 0.0, None, None

        # 提取有效深度值 (保持你原本的高效写法)
        if len(depth_img.shape) == 3:
            valid_depths = depth_img[y_indices, x_indices, self.channel_index]
        else:
            valid_depths = depth_img[y_indices, x_indices]

        # 过滤无效深度
        valid_mask = (valid_depths > 0) & (valid_depths < 2000)
        z_vals = valid_depths[valid_mask]
        u_vals = x_indices[valid_mask]
        v_vals = y_indices[valid_mask]

        # 高程截断
        # 1. 找到深度的中位数 (它必然落在螺母的真实平坦表面上)
        median_z = np.median(z_vals)
        
        # 2. 设定一个厚度阈值 (例如 3mm)。只保留中位数上下 3mm 范围内的点
        # 这样凸起的螺栓头 (比中位数近) 和 凹陷的深孔 (比中位数远) 都会被干掉
        thickness_tolerance = 0.003 
        plateau_mask = np.abs(z_vals - median_z) < thickness_tolerance
        
        # 3. 应用过滤
        z_vals = z_vals[plateau_mask]
        u_vals = u_vals[plateau_mask]
        v_vals = v_vals[plateau_mask]
        
        if len(z_vals) < 20:
            return 0.0, None, None

        # 2. NumPy 矢量化反投影
        z_m = z_vals.astype(np.float32) / self.depth_scale
        x_m = (u_vals - self.cx) * z_m / self.fx
        y_m = (v_vals - self.cy) * z_m / self.fy
        
        points = np.stack((x_m, y_m, z_m), axis=-1)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)

        # 3. [核心修复] 点云预处理：细粒度降采样 + 统计滤波
        # 对于电网螺母等微小目标，voxel_size 绝不能大于 1.5mm (0.0015)
        adjusted_voxel_size = min(self.voxel_size, 0.0015) 
        pcd = pcd.voxel_down_sample(voxel_size=adjusted_voxel_size)
        
        # 必须开启统计滤波！去除深度相机的金属高光噪点和剩余飞点
        # nb_neighbors 设小一点（比如10），因为点云已经被裁剪得很小了
        cl, ind = pcd.remove_statistical_outlier(nb_neighbors=10, std_ratio=1.5)
        pcd = pcd.select_by_index(ind)

        if len(pcd.points) < 10:
            return 0.0, None, None
            
        # 点云可视化窗口
        # o3d.visualization.draw_geometries([pcd], window_name="Check 3D Distortion")

        # 4. [核心修复] RANSAC 平面拟合
        try:
            # 收紧 RANSAC 阈值：对于微小目标，1mm (0.001) 是更好的选择
            adjusted_ransac_dist = min(self.ransac_dist, 0.001) 
            plane_model, inliers = pcd.segment_plane(
                distance_threshold=adjusted_ransac_dist,
                ransac_n=self.ransac_n,
                num_iterations=self.num_iterations
            )
        except Exception as e:
            return 0.0, None, None

        a, b, c, d_plane = plane_model
        
        # 确保法向量指向相机方向 (Z < 0)
        normal_vector = np.array([a, b, c])
        normal_vector = normal_vector / np.linalg.norm(normal_vector)
        if normal_vector[2] > 0: 
            normal_vector = -normal_vector
            d_plane = -d_plane

        # 5. 计算倾角 (与 Z 轴夹角)
        camera_axis = np.array([0, 0, 1]) 
        cos_theta = abs(np.dot(normal_vector, camera_axis))
        angle_rad = np.arccos(np.clip(cos_theta, -1.0, 1.0))
        angle_deg = np.degrees(angle_rad)

        # 6. 计算精确的 3D 中心点 (射线-平面求交)
        u_c, v_c = center_2d
        x_norm = (u_c - self.cx) / self.fx
        y_norm = (v_c - self.cy) / self.fy
        
        denom = normal_vector[0] * x_norm + normal_vector[1] * y_norm + normal_vector[2]
        if abs(denom) > 1e-6:
            z_center = -d_plane / denom
            x_center = x_norm * z_center
            y_center = y_norm * z_center
            center_3d = np.array([x_center, y_center, z_center])
        else:
            center_3d = None
        
        # print(f"倾角: {angle_deg:.2f}°, 法向量: {normal_vector}, 3D中心点: {center_3d}")

        return angle_deg, normal_vector, center_3d