import cv2
import numpy as np

class Visualizer:
    def __init__(self, font_scale=0.5, thickness=1):
        self.font = cv2.FONT_HERSHEY_DUPLEX
        self.font_scale = font_scale
        self.thickness = thickness
        # HUD 颜色定义
        self.colors = {
            'line': (0, 255, 255),    # 引出线颜色 (黄色)
            'text': (255, 255, 255),  # 白字
            'bg': (0, 0, 0),          # 黑底
            'ok': (0, 255, 0),        # 绿色 (正常)
            'warn': (0, 165, 255)     # 橙色 (警告)
        }

    def draw_object(self, image, obj):
        h, w = image.shape[:2]
        x1, y1, x2, y2 = map(int, obj.bbox)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        
        # 1. 判断姿态状态
        is_good = abs(obj.tilt_angle) < 30 and obj.score > 0.8
        theme_color = self.colors['ok'] if is_good else self.colors['warn']

        # 2. 绘制极简的四角框 (Corner Box) - 保持视野通透
        self._draw_corners(image, x1, y1, x2, y2, theme_color)
        
        # 3. 绘制十字准星 (代替圆点)
        if obj.center_2d is not None:
            self._draw_reticle(image, obj.center_2d, theme_color)

        # 4. 侧边引出线布局 ===
        # 构造显示文本 (合并为多行)
        z_mm = obj.center_3d[2] * 1000 if obj.center_3d is not None else 0
        lines = [
            f"{obj.label} {obj.score:.0%}",
            f"Z:{z_mm:.0f}mm A:{obj.tilt_angle:.1f}"
        ]
        
        # 决定引出方向：物体在画面左侧->往左引，物体在右侧->往右引
        # 这样可以将文字推向画面边缘，留出中间的操作空间
        direction = 'left' if cx < w / 2 else 'right'
        
        self._draw_side_callout(image, (x1, y1, x2, y2), lines, theme_color, direction)

        # 5. 画法向量，保持不变
        if obj.normal_vector is not None and obj.center_2d is not None:
            self._draw_normal_indicator(image, obj.center_2d, obj.normal_vector, theme_color)

        # 6. 画掩膜轮廓 (仅边缘)
        if obj.contours is not None:
            self._draw_mask_contour(image, obj.contours, theme_color)

        return image

    def _draw_side_callout(self, img, bbox, text_lines, color, direction='right'):
        """
        绘制带折线的侧边说明标签
        """
        x1, y1, x2, y2 = bbox
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        
        # 参数设置
        margin_x = 20  # 引出线横向长度
        line_thickness = 1
        
        # 计算文字块的总大小
        max_w = 0
        total_h = 0
        line_heights = []
        base_line = 5
        
        for line in text_lines:
            (tw, th), bl = cv2.getTextSize(line, self.font, self.font_scale, 1)
            max_w = max(max_w, tw)
            line_heights.append(th + bl + 4) # 行间距
            total_h += th + bl + 4

        # 确定锚点和文字起始点
        if direction == 'right':
            anchor_start = (x2, y1 + (y2 - y1)//4) # 从框的右上部引出，避开下方物体
            elbow_pt = (x2 + margin_x, anchor_start[1]) # 拐点
            text_x = elbow_pt[0] + 5
        else: # left
            anchor_start = (x1, y1 + (y2 - y1)//4) # 从框的左上部引出
            elbow_pt = (x1 - margin_x, anchor_start[1])
            text_x = elbow_pt[0] - max_w - 5

        text_y_start = elbow_pt[1] - total_h // 2
        
        # --- 绘制图形 ---
        
        # 1. 画引出线 (折线)
        # 从物体边缘 -> 拐点
        cv2.line(img, anchor_start, elbow_pt, color, line_thickness)
        # 给引出线加个小圆点端点，更有科技感
        cv2.circle(img, anchor_start, 2, color, -1)
        
        # 2. 绘制文字背景条 (半透明黑底)
        # 稍微扩大一点背景框
        bg_p1 = (text_x - 4, text_y_start - 4)
        bg_p2 = (text_x + max_w + 4, text_y_start + total_h + 4)
        
        sub_img = img[bg_p1[1]:bg_p2[1], bg_p1[0]:bg_p2[0]]
        if sub_img.shape[0] > 0 and sub_img.shape[1] > 0:
            black_rect = np.zeros_like(sub_img)
            res = cv2.addWeighted(sub_img, 0.4, black_rect, 0.6, 0) # 0.6的透明度
            img[bg_p1[1]:bg_p2[1], bg_p1[0]:bg_p2[0]] = res
            
        # 给背景框加个边框
        cv2.rectangle(img, bg_p1, bg_p2, color, 1)

        # 3. 绘制文字
        curr_y = text_y_start
        for i, line in enumerate(text_lines):
            # 文字垂直居中偏移
            th = line_heights[i]
            curr_y += th - 4
            cv2.putText(img, line, (text_x, curr_y), self.font, self.font_scale, self.colors['text'], 1, cv2.LINE_AA)

    def _draw_corners(self, img, x1, y1, x2, y2, color):
        # 保持之前的四角框逻辑
        line_len = int(min(x2-x1, y2-y1) * 0.2) # 动态长度
        t = self.thickness
        cv2.line(img, (x1, y1), (x1 + line_len, y1), color, t)
        cv2.line(img, (x1, y1), (x1, y1 + line_len), color, t)
        cv2.line(img, (x2, y1), (x2 - line_len, y1), color, t)
        cv2.line(img, (x2, y1), (x2, y1 + line_len), color, t)
        cv2.line(img, (x1, y2), (x1 + line_len, y2), color, t)
        cv2.line(img, (x1, y2), (x1, y2 - line_len), color, t)
        cv2.line(img, (x2, y2), (x2 - line_len, y2), color, t)
        cv2.line(img, (x2, y2), (x2, y2 - line_len), color, t)

    def _draw_reticle(self, img, center, color):
        # 保持之前的十字准星逻辑
        cx, cy = map(int, center)
        size = 10
        gap = 3
        cv2.line(img, (cx - size, cy), (cx - gap, cy), color, 1)
        cv2.line(img, (cx + gap, cy), (cx + size, cy), color, 1)
        cv2.line(img, (cx, cy - size), (cx, cy - gap), color, 1)
        cv2.line(img, (cx, cy + gap), (cx, cy + size), color, 1)

    def _draw_normal_indicator(self, img, center, normal, color):
        """
        绘制法向量箭头
        """
        cx, cy = map(int, center)
        
        # 长度系数
        length_scale = 120 
        
        # 简单的正交投影：只取 x, y 分量
        dx = int(normal[0] * length_scale)
        dy = int(normal[1] * length_scale)
        
        end_point = (cx + dx, cy + dy)

        # 只有当长度足够时才画，防止画出一个点 ===
        if abs(dx) > 2 or abs(dy) > 2:
            # 恢复使用箭头 (arrowedLine)
            # tipLength=0.3 表示箭头尖端的比例
            cv2.arrowedLine(img, (cx, cy), end_point, color, 2, line_type=cv2.LINE_AA, tipLength=0.3)
        else:
            # 如果法向量完全垂直于屏幕（正对相机），X/Y 分量几乎为0
            # 此时画一个同心圆，表示"正对"
            cv2.circle(img, (cx, cy), 5, color, 1)

    def _draw_mask_contour(self, img, contours, color):
        """
        绘制 Mask 的边缘轮廓 (HUD 风格：只画线，不填充)
        """
        # 绘制轮廓
        # thickness=1: 细线，不遮挡
        cv2.drawContours(img, contours, -1, color, 1, cv2.LINE_AA)
        
        # 绘制填充
        overlay = img.copy()
        cv2.drawContours(overlay, contours, -1, color, -1) # -1 表示填充
        cv2.addWeighted(overlay, 0.1, img, 0.9, 0, img) # 10% 透明度混合

    def draw_selection_effect(self, img, obj):
        """
        绘制物体被选定/锁定的效果 (HUD 风格)
        """
        x1, y1, x2, y2 = map(int, obj.bbox)
        
        # === 参数设置 ===
        # 锁定框颜色：推荐青色 (Cyan) 或 金色 (Gold) 或 亮白
        lock_color = (255, 255, 0) # 青色 (B, G, R)
        padding = 5  # 锁定框比检测框大一圈
        line_len = 15 # 角落线的长度
        thickness = 3 # 锁定框要更粗
        
        # 计算外扩坐标
        px1, py1 = x1 - padding, y1 - padding
        px2, py2 = x2 + padding, y2 + padding
        
        # === 1. 绘制四个加粗的角落 (Bracket Style) ===
        # Top-Left
        cv2.line(img, (px1, py1), (px1 + line_len, py1), lock_color, thickness)
        cv2.line(img, (px1, py1), (px1, py1 + line_len), lock_color, thickness)
        # Top-Right
        cv2.line(img, (px2, py1), (px2 - line_len, py1), lock_color, thickness)
        cv2.line(img, (px2, py1), (px2, py1 + line_len), lock_color, thickness)
        # Bottom-Left
        cv2.line(img, (px1, py2), (px1 + line_len, py2), lock_color, thickness)
        cv2.line(img, (px1, py2), (px1, py2 - line_len), lock_color, thickness)
        # Bottom-Right
        cv2.line(img, (px2, py2), (px2 - line_len, py2), lock_color, thickness)
        cv2.line(img, (px2, py2), (px2, py2 - line_len), lock_color, thickness)

        # === 2. 绘制 "LOCKED" 状态标签 ===
        # 在框的顶部中间显示
        text = "SELECTED"
        # 计算文字宽度以便居中
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        tx = px1 + (px2 - px1)//2 - tw//2
        ty = py1 - 10
        
        # 画文字背景 (黑底)
        cv2.rectangle(img, (tx - 5, ty - th - 5), (tx + tw + 5, ty + 5), (0,0,0), -1)
        # 画文字
        cv2.putText(img, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, lock_color, 2)

        # === 3. (可选) 绘制虚线连接屏幕中心 ===
        # 模拟一种“注视”的感觉
        # h, w = img.shape[:2]
        # screen_center = (w // 2, h // 2)
        # obj_center = ((x1 + x2) // 2, (y1 + y2) // 2)
        
        # # 画一条淡淡的线
        # cv2.line(img, screen_center, obj_center, lock_color, 1, cv2.LINE_AA)
        # # 在物体中心画一个小圆圈
        # cv2.circle(img, obj_center, 8, lock_color, 1)

        return img
    
    def draw_screen_center(self, img):
        """
        绘制屏幕中心准星 (HUD 风格)
        特点：带中心缺口（不遮挡视线），带黑色描边（适应所有背景）
        """
        h, w = img.shape[:2]
        cx, cy = w // 2, h // 2
        
        # === 参数设置 ===
        size = 15       # 准星线条长度
        gap = 6         # 中心缺口大小 (越大中间空得越多)
        color_fg = (255, 255, 255)  # 前景色：推荐青色或亮白
        color_bg = (0, 0, 0)      # 背景色：黑色 (用于描边)
        
        # 定义四个线段的坐标 (左、右、上、下)
        lines = [
            ((cx - size, cy), (cx - gap, cy)), # 左
            ((cx + gap, cy), (cx + size, cy)), # 右
            ((cx, cy - size), (cx, cy - gap)), # 上
            ((cx, cy + gap), (cx, cy + size))  # 下
        ]
        
        # === 1. 先画黑色描边 (粗线) ===
        for p1, p2 in lines:
            cv2.line(img, p1, p2, color_bg, 2, cv2.LINE_AA)
            
        # === 2. 再画亮色内芯 (细线) ===
        for p1, p2 in lines:
            cv2.line(img, p1, p2, color_fg, 1, cv2.LINE_AA)

        # === 3. (可选) 画个中心微点 ===
        # 如果你希望正中心有个极其微小的点用于精细对准
        cv2.circle(img, (cx, cy), 1, color_fg, -1)

        return img