import cv2
import numpy as np

class GeometryProcessor:
    @staticmethod
    def getCenter(mask):
        """
        凸包 + 最小外接椭圆计算质心
        :param mask: numpy array, 二值掩膜 (uint8)
        :return: (cx, cy) 质心坐标，若无法计算则返回 (None, None)
        """
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            hull = cv2.convexHull(largest_contour)
            if len(hull) >= 5: # fitEllipse 需要至少5个点
                ellipse = cv2.fitEllipse(hull)
                cx, cy = ellipse[0]
                return int(cx), int(cy)
            else: # 点数不足，使用矩心
                M = cv2.moments(largest_contour)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    return cx, cy
        return None, None