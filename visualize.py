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
            'warn': (0, 165, 255),    # 橙色 (警告)
            'short_edge': (255, 255, 0),  # 短边颜色 (青色)
            'outline': (0, 0, 0),     # 旋转框描边
            'axis': (255, 255, 255)   # 长轴指示线
        }
        self._callout_layouts = {}  # 当前帧 HUD 引出标签布局缓存

    def draw_object(self, image, obj):
        h, w = image.shape[:2]
        x1, y1, x2, y2 = map(int, obj.bbox)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        
        # 1. 判断姿态状态
        is_good = obj.tilt_angle is not None and abs(obj.tilt_angle) < 30 and obj.score > 0.8
        theme_color = self.colors['ok'] if is_good else self.colors['warn']

        # 2. 若存在旋转角则绘制旋转框，否则绘制四角框
        if obj.rotation_angle is not None:
            rotated_box_drawn = self._draw_rotated_box(image, obj.rotated_rect, theme_color)
            if not rotated_box_drawn:
                self._draw_corners(image, x1, y1, x2, y2, theme_color)
        else:
            self._draw_corners(image, x1, y1, x2, y2, theme_color)
        
        # 3. 绘制十字准星 (代替圆点)
        if obj.center_2d is not None:
            self._draw_reticle(image, obj.center_2d, theme_color)

        # 4. === 侧边引出线布局 ===
        lines = self._build_object_lines(obj)
        direction = 'left' if cx < w / 2 else 'right'
        layout = self._callout_layouts.get(id(obj))
        self._draw_side_callout(image, (x1, y1, x2, y2), lines, theme_color, direction, layout)

        # 5. 画法向量，保持不变
        if obj.normal_vector is not None and obj.center_2d is not None:
            self._draw_normal_indicator(image, obj.center_2d, obj.normal_vector, theme_color)

        # 6. 画掩膜轮廓 (仅边缘)
        if obj.contours is not None:
            self._draw_mask_contour(image, obj.contours, theme_color)

        return image

    def prepare_layout(self, image_shape, results):
        """
        根据当前帧所有目标预计算 HUD 引出标签布局。
        results 默认已按中心点 x 从左到右排序。
        """
        self._callout_layouts = self._compute_callout_layouts(image_shape, results)

    def _build_object_lines(self, obj):
        z_mm = obj.center_3d[2] * 1000 if obj.center_3d is not None else 0
        tilt_text = f"{obj.tilt_angle:.1f}" if obj.tilt_angle is not None else "N/A"
        rot_text = f"{obj.rotation_angle:.1f}" if obj.rotation_angle is not None else "N/A"
        return [
            f"{obj.label} {obj.score:.0%}",
            f"Z:{z_mm:.0f}mm A:{tilt_text} R:{rot_text}"
        ]

    def _measure_text_block(self, text_lines):
        max_w = 0
        total_h = 0
        line_heights = []

        for line in text_lines:
            (tw, th), bl = cv2.getTextSize(line, self.font, self.font_scale, 1)
            max_w = max(max_w, tw)
            line_heights.append(th + bl + 4)
            total_h += th + bl + 4

        return max_w, total_h, line_heights

    def _compute_callout_layouts(self, image_shape, results):
        h, w = image_shape[:2]
        layouts = {}
        if not results:
            return layouts

        outer_margin = 10
        text_padding = 4
        side_gap = 24
        vertical_gap = 8
        total = len(results)
        grouped_entries = {'left': [], 'right': []}

        def select_direction(idx, left_space, right_space, needed_w):
            if total <= 1:
                preferred = 'left' if left_space >= right_space else 'right'
            elif total % 2 == 1 and idx == total // 2:
                preferred = 'left' if left_space >= right_space else 'right'
            elif idx < total // 2:
                preferred = 'left'
            else:
                preferred = 'right'

            if preferred == 'left' and left_space < needed_w <= right_space:
                return 'right'
            if preferred == 'right' and right_space < needed_w <= left_space:
                return 'left'
            if left_space < needed_w and right_space < needed_w:
                return 'left' if left_space >= right_space else 'right'
            return preferred

        def assign_vertical_slots(entries):
            if not entries:
                return

            entries.sort(key=lambda item: item['preferred_top'])

            current_top = outer_margin
            for item in entries:
                max_top = max(outer_margin, h - outer_margin - item['bg_h'])
                item['bg_top'] = int(min(max(item['preferred_top'], current_top), max_top))
                current_top = item['bg_top'] + item['bg_h'] + vertical_gap

            next_bottom = h - outer_margin
            for item in reversed(entries):
                max_top = next_bottom - item['bg_h']
                if item['bg_top'] > max_top:
                    item['bg_top'] = int(max_top)
                next_bottom = item['bg_top'] - vertical_gap

            current_top = outer_margin
            for item in entries:
                if item['bg_top'] < current_top:
                    item['bg_top'] = int(current_top)
                current_top = item['bg_top'] + item['bg_h'] + vertical_gap

        for idx, obj in enumerate(results):
            x1, y1, x2, y2 = map(int, obj.bbox)
            anchor_y = y1 + (y2 - y1) // 4
            lines = self._build_object_lines(obj)
            max_w, total_h, _ = self._measure_text_block(lines)
            bg_w = max_w + text_padding * 2
            bg_h = total_h + text_padding * 2
            left_space = max(0, x1 - outer_margin)
            right_space = max(0, w - x2 - outer_margin)
            needed_w = bg_w + side_gap
            direction = select_direction(idx, left_space, right_space, needed_w)

            if direction == 'left':
                bg_left = outer_margin
                anchor_start = (x1, anchor_y)
            else:
                bg_left = w - outer_margin - bg_w
                anchor_start = (x2, anchor_y)

            bg_left = int(np.clip(bg_left, 0, max(0, w - bg_w)))
            grouped_entries[direction].append({
                'obj_key': id(obj),
                'direction': direction,
                'anchor_start': anchor_start,
                'preferred_top': int(anchor_y - bg_h / 2),
                'bg_left': bg_left,
                'bg_w': bg_w,
                'bg_h': bg_h,
            })

        for direction, entries in grouped_entries.items():
            assign_vertical_slots(entries)
            for entry in entries:
                layouts[entry['obj_key']] = {
                    'direction': direction,
                    'anchor_start': entry['anchor_start'],
                    'bg_p1': (entry['bg_left'], entry['bg_top']),
                    'bg_p2': (entry['bg_left'] + entry['bg_w'], entry['bg_top'] + entry['bg_h']),
                    'text_x': entry['bg_left'] + text_padding,
                    'text_y_start': entry['bg_top'] + text_padding,
                }

        return layouts

    def _draw_side_callout(self, img, bbox, text_lines, color, direction='right', layout=None):
        """
        绘制带折线的侧边说明标签
        """
        line_thickness = 1
        text_padding = 4
        outer_margin = 10
        margin_x = 20
        _, _, line_heights = self._measure_text_block(text_lines)

        if layout is None:
            h, w = img.shape[:2]
            x1, y1, x2, y2 = bbox
            anchor_y = y1 + (y2 - y1) // 4
            max_w, total_h, _ = self._measure_text_block(text_lines)
            bg_w = max_w + text_padding * 2
            bg_h = total_h + text_padding * 2

            if direction == 'right':
                bg_left = min(w - outer_margin - bg_w, x2 + margin_x)
                anchor_start = (x2, anchor_y)
            else:
                bg_left = max(outer_margin, x1 - margin_x - bg_w)
                anchor_start = (x1, anchor_y)

            bg_left = int(np.clip(bg_left, 0, max(0, w - bg_w)))
            bg_top = int(np.clip(anchor_y - bg_h / 2, outer_margin, max(outer_margin, h - outer_margin - bg_h)))
            layout = {
                'direction': direction,
                'anchor_start': anchor_start,
                'bg_p1': (bg_left, bg_top),
                'bg_p2': (bg_left + bg_w, bg_top + bg_h),
                'text_x': bg_left + text_padding,
                'text_y_start': bg_top + text_padding,
            }

        direction = layout['direction']
        anchor_start = tuple(map(int, layout['anchor_start']))
        bg_p1 = tuple(map(int, layout['bg_p1']))
        bg_p2 = tuple(map(int, layout['bg_p2']))
        text_x = int(layout['text_x'])
        text_y_start = int(layout['text_y_start'])

        entry_y = (bg_p1[1] + bg_p2[1]) // 2
        if direction == 'right':
            entry_point = (bg_p1[0], entry_y)
            elbow_x = min(entry_point[0] - 4, anchor_start[0] + 18)
            elbow_x = max(anchor_start[0] + 4, elbow_x)
        else:
            entry_point = (bg_p2[0], entry_y)
            elbow_x = max(entry_point[0] + 4, anchor_start[0] - 18)
            elbow_x = min(anchor_start[0] - 4, elbow_x)

        elbow_start = (elbow_x, anchor_start[1])
        elbow_end = (elbow_x, entry_point[1])

        # 1. 画引出线（水平 + 垂直 + 水平）
        cv2.line(img, anchor_start, elbow_start, color, line_thickness, cv2.LINE_AA)
        if elbow_start != elbow_end:
            cv2.line(img, elbow_start, elbow_end, color, line_thickness, cv2.LINE_AA)
        cv2.line(img, elbow_end, entry_point, color, line_thickness, cv2.LINE_AA)
        cv2.circle(img, anchor_start, 2, color, -1)

        # 2. 绘制文字背景条（半透明黑底）
        sub_img = img[bg_p1[1]:bg_p2[1], bg_p1[0]:bg_p2[0]]
        if sub_img.shape[0] > 0 and sub_img.shape[1] > 0:
            black_rect = np.zeros_like(sub_img)
            res = cv2.addWeighted(sub_img, 0.4, black_rect, 0.6, 0)
            img[bg_p1[1]:bg_p2[1], bg_p1[0]:bg_p2[0]] = res

        cv2.rectangle(img, bg_p1, bg_p2, color, 1)

        # 3. 绘制文字
        curr_y = text_y_start
        for i, line in enumerate(text_lines):
            curr_y += line_heights[i] - 4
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

    def _draw_rotated_box(self, img, rotated_rect, color):
        if rotated_rect is None:
            return False

        box = cv2.boxPoints(rotated_rect)
        box = np.rint(box).astype(np.int32)

        outline_color = self.colors['outline']
        short_edge_color = self.colors['short_edge']
        axis_color = self.colors['axis']
        base_thickness = max(self.thickness, 1)
        long_thickness = base_thickness + 2
        short_thickness = base_thickness + 1
        outline_extra = 2
        corner_radius = max(2, base_thickness + 1)

        edges = []
        for i in range(4):
            p1 = box[i]
            p2 = box[(i + 1) % 4]
            length = float(np.linalg.norm(p2 - p1))
            midpoint = np.rint((p1 + p2) / 2.0).astype(np.int32)
            edges.append({
                'p1': tuple(p1),
                'p2': tuple(p2),
                'length': length,
                'midpoint': tuple(midpoint)
            })

        lengths = [edge['length'] for edge in edges]
        max_len = max(lengths)
        min_len = min(lengths)

        if np.isclose(max_len, min_len, atol=1.0):
            for edge in edges:
                cv2.line(img, edge['p1'], edge['p2'], outline_color, long_thickness + outline_extra, cv2.LINE_AA)
                cv2.line(img, edge['p1'], edge['p2'], color, long_thickness, cv2.LINE_AA)
        else:
            threshold = (max_len + min_len) / 2.0
            short_edge_midpoints = []
            for edge in edges:
                is_long_edge = edge['length'] >= threshold
                edge_color = color if is_long_edge else short_edge_color
                edge_thickness = long_thickness if is_long_edge else short_thickness
                cv2.line(img, edge['p1'], edge['p2'], outline_color, edge_thickness + outline_extra, cv2.LINE_AA)
                cv2.line(img, edge['p1'], edge['p2'], edge_color, edge_thickness, cv2.LINE_AA)
                if not is_long_edge:
                    short_edge_midpoints.append(edge['midpoint'])

            if len(short_edge_midpoints) == 2:
                cv2.line(img, short_edge_midpoints[0], short_edge_midpoints[1], outline_color, short_thickness + 2, cv2.LINE_AA)
                cv2.line(img, short_edge_midpoints[0], short_edge_midpoints[1], axis_color, 1, cv2.LINE_AA)

        for point in box:
            center = tuple(point)
            cv2.circle(img, center, corner_radius + 1, outline_color, -1, cv2.LINE_AA)
            cv2.circle(img, center, corner_radius, color, -1, cv2.LINE_AA)

        return True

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
        padding = 10  # 锁定框比检测框大一圈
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

        # === 2. 绘制 "SELECTED" 状态标签 ===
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