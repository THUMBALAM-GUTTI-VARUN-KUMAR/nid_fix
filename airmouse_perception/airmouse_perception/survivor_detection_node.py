#!/usr/bin/env python3
import json
import math
import cv2
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from cv_bridge import CvBridge
from sensor_msgs.msg import Image, LaserScan
from std_msgs.msg import Int32, String
from tf2_ros import Buffer, TransformListener


class SurvivorDetectionNode(Node):
    def __init__(self):
        super().__init__('survivor_detection_node')
        self.declare_parameter('input_topic', '/airmouse/camera/image')
        self.declare_parameter('scan_topic', '/scan')
        self.declare_parameter('count_topic', '/airmouse/survivor_count')
        self.declare_parameter('min_contour_area', 900.0)
        self.declare_parameter('target_height_m', 0.65)
        self.declare_parameter('match_distance', 110.0)
        self.declare_parameter('track_timeout', 2.5)
        self.declare_parameter('confirm_frames', 3)
        self.declare_parameter('camera_hfov', 1.35)
        self.declare_parameter('max_detect_distance', 3.5)
        self.declare_parameter('max_bearing_rad', 0.45)
        self.declare_parameter('dedup_radius', 2.8)
        self.declare_parameter('arena_origin_x', -0.5)
        self.declare_parameter('arena_origin_y', 0.6)
        self.declare_parameter('arena_grid_size', 15)
        self.declare_parameter('grid_cell_size', 1.0)

        self.input_topic = self.get_parameter('input_topic').value
        self.scan_topic = self.get_parameter('scan_topic').value
        self.count_topic = self.get_parameter('count_topic').value
        self.min_area = float(self.get_parameter('min_contour_area').value)
        self.target_height_m = float(self.get_parameter('target_height_m').value)
        self.match_distance = float(self.get_parameter('match_distance').value)
        self.track_timeout = float(self.get_parameter('track_timeout').value)
        self.confirm_frames = int(self.get_parameter('confirm_frames').value)
        self.camera_hfov = float(self.get_parameter('camera_hfov').value)
        self.max_detect_dist = float(self.get_parameter('max_detect_distance').value)
        self.max_bearing_rad = float(self.get_parameter('max_bearing_rad').value)
        self.dedup_radius = float(self.get_parameter('dedup_radius').value)
        self.arena_origin_x = float(self.get_parameter('arena_origin_x').value)
        self.arena_origin_y = float(self.get_parameter('arena_origin_y').value)
        self.arena_grid_size = int(self.get_parameter('arena_grid_size').value)
        self.grid_cell_size = float(self.get_parameter('grid_cell_size').value)

        self.bridge = CvBridge()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.latest_scan = None

        self.publisher = self.create_publisher(Int32, self.count_topic, 10)
        self.tags_pub = self.create_publisher(String, '/airmouse/survivors', 10)
        self.subscription = self.create_subscription(
            Image, self.input_topic, self.image_callback, qos_profile_sensor_data
        )
        self.scan_sub = self.create_subscription(
            LaserScan, self.scan_topic, self.scan_callback, qos_profile_sensor_data
        )

        self.tracks = {}
        self.next_track_id = 0
        self.tagged_survivors = []
        self.get_logger().info('Survivor detection started (LiDAR-projected deduplicated grid tagging active)')

    def scan_callback(self, msg: LaserScan):
        self.latest_scan = msg

    def _estimate_range(self, bearing: float):
        scan = self.latest_scan
        if scan is None or not scan.ranges or scan.angle_increment == 0.0:
            return None
        half_window = math.radians(6.0)
        valid = []
        for i, r in enumerate(scan.ranges):
            if not math.isfinite(r) or r < max(0.30, scan.range_min) or r > scan.range_max:
                continue
            a = scan.angle_min + i * scan.angle_increment
            diff = math.atan2(math.sin(a - bearing), math.cos(a - bearing))
            if abs(diff) <= half_window:
                valid.append(r)
        return min(valid) if valid else None

    def _get_map_pose(self, stamp_msg):
        try:
            stamp = Time.from_msg(stamp_msg)
            tf = self.tf_buffer.lookup_transform(
                'map', 'base_link', stamp, timeout=Duration(seconds=0.2)
            )
        except Exception:
            try:
                tf = self.tf_buffer.lookup_transform('map', 'base_link', Time())
            except Exception:
                return None
        x = float(tf.transform.translation.x)
        y = float(tf.transform.translation.y)
        q = tf.transform.rotation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        return x, y, yaw

    def _record_survivor(self, stamp_msg, cx: float, img_width: int, bbox_h: float) -> bool:
        pose = self._get_map_pose(stamp_msg)
        if pose is None:
            return False
        bx, by, yaw = pose
        bearing = ((img_width * 0.5 - cx) / max(img_width * 0.5, 1.0)) * (self.camera_hfov * 0.5)
        if abs(bearing) > self.max_bearing_rad:
            return False
        focal_px = (img_width * 0.5) / max(math.tan(self.camera_hfov * 0.5), 1e-3)
        cam_dist = (focal_px * self.target_height_m) / max(float(bbox_h), 1.0)
        cam_dist = max(0.6, min(10.0, cam_dist))
        # Reject distant sightings BEFORE checking LiDAR (prevents a nearby wall from turning a far blob into a fake close survivor)
        if cam_dist > self.max_detect_dist:
            return False
        lidar_dist = self._estimate_range(bearing)
        if lidar_dist is not None and abs(lidar_dist - cam_dist) <= 1.0:
            dist = lidar_dist
        else:
            dist = cam_dist

        sx = bx + dist * math.cos(yaw + bearing)
        sy = by + dist * math.sin(yaw + bearing)
        raw_gx = int(math.floor((sx - self.arena_origin_x) / max(self.grid_cell_size, 1e-3)))
        raw_gy = int(math.floor((sy - self.arena_origin_y) / max(self.grid_cell_size, 1e-3)))
        gx = max(0, min(self.arena_grid_size - 1, raw_gx))
        gy = max(0, min(self.arena_grid_size - 1, raw_gy))
        cell_label = f"{chr(ord('A') + gx)}{gy + 1}"

        for s in self.tagged_survivors:
            same_cell = (s['grid'][0] == gx and s['grid'][1] == gy)
            near_world = math.hypot(s['world'][0] - sx, s['world'][1] - sy) < self.dedup_radius
            if same_cell or near_world:
                return True
        if len(self.tagged_survivors) >= 6:
            return True

        entry = {
            'id': len(self.tagged_survivors) + 1,
            'grid': [gx, gy],
            'cell': cell_label,
            'world': [round(sx, 2), round(sy, 2)],
        }
        self.tagged_survivors.append(entry)
        self.get_logger().info(
            f"Survivor #{entry['id']} tagged at 1m arena grid {cell_label} ({gx}, {gy}) "
            f"world=({sx:.2f}, {sy:.2f}) dist={dist:.2f}m"
        )
        return True

    def detect_red_survivors(self, image):
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        # Strict high-saturation pure red (excludes amber/orange wall trim & lighting reflections)
        mask_1 = cv2.inRange(hsv, (0, 150, 100), (6, 255, 255))
        mask_2 = cv2.inRange(hsv, (174, 150, 100), (180, 255, 255))
        mask = cv2.bitwise_or(mask_1, mask_2)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections = []
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < self.min_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            if w <= 0 or h <= 0:
                continue
            aspect = w / float(h)
            if not (0.35 <= aspect <= 2.4):
                continue
            detections.append((x + w // 2, y + h // 2, float(h)))
        return detections

    def update_tracks(self, detections, stamp_msg, img_width: int):
        now = self.get_clock().now().nanoseconds / 1e9
        expired = [tid for tid, t in self.tracks.items() if now - t['time'] > self.track_timeout]
        for tid in expired:
            del self.tracks[tid]

        unmatched = list(detections)
        for track in self.tracks.values():
            if not unmatched:
                break
            ox, oy = track['center']
            nearest = min(unmatched, key=lambda pt: (pt[0] - ox) ** 2 + (pt[1] - oy) ** 2)
            if (nearest[0] - ox) ** 2 + (nearest[1] - oy) ** 2 <= self.match_distance ** 2:
                track['center'] = (nearest[0], nearest[1])
                track['height'] = nearest[2]
                track['time'] = now
                track['hits'] += 1
                if track['hits'] >= self.confirm_frames and not track['recorded']:
                    if self._record_survivor(stamp_msg, nearest[0], img_width, nearest[2]):
                        track['recorded'] = True
                unmatched.remove(nearest)

        for cx, cy, bbox_h in unmatched:
            self.tracks[self.next_track_id] = {
                'center': (cx, cy),
                'height': bbox_h,
                'time': now,
                'hits': 1,
                'recorded': False,
            }
            self.next_track_id += 1
            if self.confirm_frames <= 1:
                if self._record_survivor(stamp_msg, cx, img_width, bbox_h):
                    self.tracks[self.next_track_id - 1]['recorded'] = True

        self.publisher.publish(Int32(data=len(self.tagged_survivors)))
        self.tags_pub.publish(String(data=json.dumps(self.tagged_survivors)))

    def image_callback(self, msg):
        try:
            image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self.update_tracks(self.detect_red_survivors(image), msg.header.stamp, image.shape[1])
        except Exception as error:
            self.get_logger().error(f'Image processing failed: {error}')


def main(args=None):
    rclpy.init(args=args)
    node = SurvivorDetectionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
