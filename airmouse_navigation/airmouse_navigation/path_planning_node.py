import collections
import heapq
import math

import numpy as np
try:
    import cv2
except ImportError:
    cv2 = None

try:
    from scipy.ndimage import distance_transform_edt as _scipy_edt
except ImportError:
    _scipy_edt = None


def distance_transform_edt(mask, max_radius=25):
    if cv2 is not None:
        return cv2.distanceTransform(
            np.asarray(mask, dtype=np.uint8), cv2.DIST_L2, 5
        ).astype(np.float32)
    if _scipy_edt is not None:
        return _scipy_edt(mask)
    zero_mask = ~np.asarray(mask, dtype=bool)
    inf = float('inf')
    dx2 = np.where(zero_mask, 0.0, inf)
    for d in range(1, max_radius + 1):
        d_sq = float(d * d)
        if d < dx2.shape[1]:
            dx2[:, d:] = np.minimum(dx2[:, d:], np.where(zero_mask[:, :-d], d_sq, inf))
            dx2[:, :-d] = np.minimum(dx2[:, :-d], np.where(zero_mask[:, d:], d_sq, inf))
    d2 = dx2.copy()
    for d in range(1, max_radius + 1):
        d_sq = float(d * d)
        if d < d2.shape[0]:
            d2[d:, :] = np.minimum(d2[d:, :], dx2[:-d, :] + d_sq)
            d2[:-d, :] = np.minimum(d2[:-d, :], dx2[d:, :] + d_sq)
    return np.sqrt(d2)


import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from rclpy.time import Time

from nav_msgs.msg import OccupancyGrid, Path
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener


class AStarPlanner:
    def __init__(self, grid, wall_clearance=None, cell_penalty=None):
        self.grid = grid
        self.wall_clearance = wall_clearance
        self.cell_penalty = cell_penalty
        self.height, self.width = grid.shape

    def is_free(self, point):
        x, y = point
        return 0 <= x < self.width and 0 <= y < self.height and self.grid[y, x] == 0

    def neighbors(self, point):
        x, y = point
        grid = self.grid
        wc = self.wall_clearance
        cp = self.cell_penalty
        w, h = self.width, self.height
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            nx, ny = x + dx, y + dy
            if not (0 <= nx < w and 0 <= ny < h and grid[ny, nx] == 0):
                continue
            if dx and dy:
                if grid[y, nx] != 0 or grid[ny, x] != 0:
                    continue
                step = 1.41421356237
            else:
                step = 1.0
            if wc is not None:
                c = float(wc[ny, nx])
                if c < 9.0:
                    step += (9.0 - c) * 0.45
            if cp is not None:
                step += float(cp[ny, nx])
            yield (nx, ny), step

    def plan(self, start, goal):
        if not self.is_free(start) or not self.is_free(goal):
            return []
        if start == goal:
            return [start]
        gx, gy = goal
        queue = [(math.hypot(start[0] - gx, start[1] - gy), 0.0, start)]
        costs = {start: 0.0}
        parent = {}
        while queue:
            _, cost, current = heapq.heappop(queue)
            if cost > costs[current]:
                continue
            if current == goal:
                path = [current]
                while current in parent:
                    current = parent[current]
                    path.append(current)
                return path[::-1]
            for nxt, movement_cost in self.neighbors(current):
                new_cost = cost + movement_cost
                if new_cost < costs.get(nxt, float('inf')):
                    costs[nxt] = new_cost
                    parent[nxt] = current
                    h_cost = math.hypot(nxt[0] - gx, nxt[1] - gy)
                    heapq.heappush(queue, (new_cost + h_cost, new_cost, nxt))
        return []


class PathPlanningNode(Node):
    def __init__(self):
        super().__init__('path_planning_node')
        self.declare_parameter('inflation_radius', 0.15)
        self.declare_parameter('planning_period', 0.8)
        self.declare_parameter('occupied_threshold', 50)
        self.declare_parameter('flight_altitude', 1.25)
        self.declare_parameter('base_frame', 'base_link')
        self.declare_parameter('map_topic', '/map')
        self.declare_parameter('mission_topic', '/airmouse/mission_state')
        self.declare_parameter('min_goal_distance', 0.65)
        self.declare_parameter('goal_reached_radius', 0.45)
        self.declare_parameter('blacklist_radius', 0.55)
        self.declare_parameter('min_frontier_cells', 4)
        self.declare_parameter('goal_timeout', 30.0)
        self.declare_parameter('blacklist_duration', 45.0)
        self.declare_parameter('use_arena_geofence', True)
        self.declare_parameter('arena_min_x', -0.45)
        self.declare_parameter('arena_max_x', 14.45)
        self.declare_parameter('arena_min_y', 0.65)
        self.declare_parameter('arena_max_y', 15.55)
        self.declare_parameter('use_entrance_override', True)
        self.declare_parameter('entrance_trigger_y', 1.05)
        self.declare_parameter('entrance_target_x', 0.0)
        self.declare_parameter('entrance_target_y', 1.15)
        self.declare_parameter('enable_room_sweep', True)
        self.declare_parameter('room_clearance_threshold', 0.56)
        self.declare_parameter('room_sweep_duration', 10.5)

        self.goal_world = None
        self.goal_best_path_m = float('inf')
        self.goal_progress_time = 0.0
        self.goal_set_time = 0.0
        self.blacklist = []
        self.visited_cells = set()
        self.camera_seen_bins = set()
        self.breadcrumb_trail = []
        self.swept_rooms = []
        self.sweep_active = False
        self.sweep_start_time = 0.0
        self.sweep_last_yaw = None
        self.sweep_accum_yaw = 0.0
        self.entered_maze = False
        self.map_msg = None
        self.entry_position = None
        self.mission_state = 'INIT'
        self.last_wall_clearance = None
        self.return_path_world = []
        self.last_return_plan_time = -1e9

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        map_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE
        )
        self.map_sub = self.create_subscription(
            OccupancyGrid, self.get_parameter('map_topic').value, self.map_callback, map_qos
        )
        self.mission_sub = self.create_subscription(
            String, self.get_parameter('mission_topic').value, self.mission_callback, 10
        )
        self.path_pub = self.create_publisher(Path, '/planned_path', 10)
        self.waypoint_pub = self.create_publisher(PoseStamped, '/next_waypoint', 10)
        self.status_pub = self.create_publisher(String, '/planner_status', 10)
        self.timer = self.create_timer(
            float(self.get_parameter('planning_period').value), self.planning_callback
        )
        self.get_logger().info(
            'NIDAR AirMouse Path Planning Node started (fast OpenCV EDT/BFS, visual coverage & breadcrumb RTH active)'
        )

    def map_callback(self, msg):
        self.map_msg = msg

    def mission_callback(self, msg):
        new_state = msg.data.strip().upper()
        if new_state == self.mission_state:
            return
        if new_state == 'INIT':
            self.entry_position = None
            self.visited_cells.clear()
            self.camera_seen_bins.clear()
            self.breadcrumb_trail.clear()
            self.swept_rooms.clear()
            self.entered_maze = False
        self.goal_world = None
        self.sweep_active = False
        self.sweep_last_yaw = None
        self.sweep_accum_yaw = 0.0
        self.blacklist.clear()
        self.return_path_world = []
        self.last_return_plan_time = -1e9
        self.mission_state = new_state

    def publish_status(self, status):
        self.status_pub.publish(String(data=status))

    def clear_path(self, status):
        msg = Path()
        if self.map_msg is not None:
            msg.header.frame_id = self.map_msg.header.frame_id
        msg.header.stamp = self.get_clock().now().to_msg()
        self.path_pub.publish(msg)
        self.publish_status(status)

    def get_drone_pose(self):
        try:
            transform = self.tf_buffer.lookup_transform(
                self.map_msg.header.frame_id,
                self.get_parameter('base_frame').value,
                Time()
            )
            p = transform.transform.translation
            q = transform.transform.rotation
            yaw = math.atan2(
                2.0 * (q.w * q.z + q.x * q.y),
                1.0 - 2.0 * (q.y * q.y + q.z * q.z)
            )
            return float(p.x), float(p.y), float(yaw)
        except Exception:
            return None

    def map_origin_yaw(self):
        q = self.map_msg.info.origin.orientation
        return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))

    def world_to_grid(self, wx, wy):
        info = self.map_msg.info
        yaw = self.map_origin_yaw()
        dx = wx - info.origin.position.x
        dy = wy - info.origin.position.y
        gx = math.cos(yaw) * dx + math.sin(yaw) * dy
        gy = -math.sin(yaw) * dx + math.cos(yaw) * dy
        return math.floor(gx / info.resolution), math.floor(gy / info.resolution)

    def grid_to_world(self, gx, gy):
        info = self.map_msg.info
        yaw = self.map_origin_yaw()
        x = (gx + 0.5) * info.resolution
        y = (gy + 0.5) * info.resolution
        return (
            info.origin.position.x + math.cos(yaw) * x - math.sin(yaw) * y,
            info.origin.position.y + math.sin(yaw) * x + math.cos(yaw) * y,
        )

    def _inside_maze_arena(self, wx, wy):
        if not bool(self.get_parameter('use_arena_geofence').value):
            return True
        min_x = float(self.get_parameter('arena_min_x').value)
        max_x = float(self.get_parameter('arena_max_x').value)
        min_y = float(self.get_parameter('arena_min_y').value)
        max_y = float(self.get_parameter('arena_max_y').value)
        return min_x <= wx <= max_x and min_y <= wy <= max_y

    def _apply_arena_geofence(self, safe_grid):
        if not bool(self.get_parameter('use_arena_geofence').value):
            return safe_grid
        info = self.map_msg.info
        yaw = self.map_origin_yaw()
        ys, xs = np.indices((info.height, info.width), dtype=np.float32)
        lx = (xs + 0.5) * info.resolution
        ly = (ys + 0.5) * info.resolution
        c, s = math.cos(yaw), math.sin(yaw)
        wx = info.origin.position.x + c * lx - s * ly
        wy = info.origin.position.y + s * lx + c * ly
        min_x = float(self.get_parameter('arena_min_x').value)
        max_x = float(self.get_parameter('arena_max_x').value)
        min_y = float(self.get_parameter('arena_min_y').value)
        max_y = float(self.get_parameter('arena_max_y').value)
        outside = (wx < min_x) | (wx > max_x) | (wy < min_y) | (wy > max_y)
        return np.where(outside, 100, safe_grid)

    def inflate_obstacles(self, grid):
        resolution = self.map_msg.info.resolution
        radius = float(self.get_parameter('inflation_radius').value)
        threshold = int(self.get_parameter('occupied_threshold').value)
        occupied = grid >= threshold
        # Treat ONLY true unknown (-1) and occupied (>= threshold) as blocked; low-prob free (1..49) stays navigable!
        unknown = grid < 0
        padded_occ = np.pad(~occupied, 1, constant_values=False)
        wall_clearance = distance_transform_edt(padded_occ)[1:-1, 1:-1]
        self.last_wall_clearance = wall_clearance
        return np.where(
            unknown | occupied | (wall_clearance * resolution <= radius),
            100,
            0,
        ).astype(np.uint8)

    def _visited_key(self, wx, wy):
        return (int(math.floor(wx / 0.75)), int(math.floor(wy / 0.75)))

    def _cam_bin(self, wx, wy):
        return (int(math.floor(wx / 0.50)), int(math.floor(wy / 0.50)))

    def _update_visual_coverage(self, raw_grid, px, py, yaw):
        """Mark free cells visible inside the drone's forward camera FOV cone (line-of-sight occluded by walls)."""
        h, w = raw_grid.shape
        threshold = int(self.get_parameter('occupied_threshold').value)
        # Immediate area around drone
        for dx in (-0.35, 0.0, 0.35):
            for dy in (-0.35, 0.0, 0.35):
                self.camera_seen_bins.add(self._cam_bin(px + dx, py + dy))

        # Cast 11 rays across forward camera cone (±0.50 rad, up to 3.0 m)
        for k in range(-5, 6):
            ang = yaw + k * 0.10
            ca, sa = math.cos(ang), math.sin(ang)
            for step_idx in range(1, 13):
                dist = step_idx * 0.25
                rx = px + dist * ca
                ry = py + dist * sa
                gx, gy = self.world_to_grid(rx, ry)
                if not (0 <= gx < w and 0 <= gy < h):
                    break
                val = int(raw_grid[gy, gx])
                if val >= threshold or val < 0:
                    break
                self.camera_seen_bins.add(self._cam_bin(rx, ry))

    def _record_breadcrumb(self, px, py):
        if not self.breadcrumb_trail or math.dist(self.breadcrumb_trail[-1], (px, py)) >= 0.35:
            self.breadcrumb_trail.append((px, py))

    def _reachable_mask(self, safe_grid, start):
        h, w = safe_grid.shape
        if start is None:
            return safe_grid == 0
        sx, sy = start
        if not (0 <= sx < w and 0 <= sy < h and safe_grid[sy, sx] == 0):
            return np.zeros((h, w), dtype=bool)
        if cv2 is not None:
            free_u8 = (safe_grid == 0).astype(np.uint8)
            _, labels = cv2.connectedComponents(free_u8, connectivity=4)
            lbl = int(labels[sy, sx])
            if lbl <= 0:
                return np.zeros((h, w), dtype=bool)
            return labels == lbl
        mask = np.zeros((h, w), dtype=bool)
        q = collections.deque([(sx, sy)])
        mask[sy, sx] = True
        while q:
            cx, cy = q.popleft()
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < w and 0 <= ny < h and not mask[ny, nx] and safe_grid[ny, nx] == 0:
                    mask[ny, nx] = True
                    q.append((nx, ny))
        return mask

    def find_frontiers(self, raw_grid, reachable):
        unknown = raw_grid < 0
        threshold = int(self.get_parameter('occupied_threshold').value)
        free_raw = (raw_grid >= 0) & (raw_grid < threshold)
        adjacent = np.zeros_like(unknown)
        adjacent[1:, :] |= unknown[:-1, :]
        adjacent[:-1, :] |= unknown[1:, :]
        adjacent[:, 1:] |= unknown[:, :-1]
        adjacent[:, :-1] |= unknown[:, 1:]
        frontier = adjacent & free_raw
        if not np.any(frontier) or not np.any(reachable):
            return []

        h, w = frontier.shape
        info = self.map_msg.info
        use_geo = bool(self.get_parameter('use_arena_geofence').value)
        if use_geo:
            yaw = self.map_origin_yaw()
            c, s = math.cos(yaw), math.sin(yaw)
            fys, fxs = np.where(frontier)
            lx = (fxs + 0.5) * info.resolution
            ly = (fys + 0.5) * info.resolution
            wx = info.origin.position.x + c * lx - s * ly
            wy = info.origin.position.y + s * lx + c * ly
            min_x = float(self.get_parameter('arena_min_x').value)
            max_x = float(self.get_parameter('arena_max_x').value)
            min_y = float(self.get_parameter('arena_min_y').value)
            max_y = float(self.get_parameter('arena_max_y').value)
            inside = (wx >= min_x) & (wx <= max_x) & (wy >= min_y + 0.15) & (wy <= max_y)
            frontier = np.zeros((h, w), dtype=bool)
            frontier[fys[inside], fxs[inside]] = True
            if not np.any(frontier):
                return []

        min_cells = int(self.get_parameter('min_frontier_cells').value)
        resolution = info.resolution
        search_r = max(5, int(math.ceil((float(self.get_parameter('inflation_radius').value) + 0.35) / resolution)))

        clusters = []
        if cv2 is not None:
            num_lbl, lbl_img, stats, _ = cv2.connectedComponentsWithStats(
                frontier.astype(np.uint8), connectivity=8
            )
            for cid in range(1, num_lbl):
                area = int(stats[cid, cv2.CC_STAT_AREA])
                if area < min_cells:
                    continue
                cys, cxs = np.where(lbl_img == cid)
                clusters.append((list(zip(cxs.tolist(), cys.tolist())), area))
        else:
            fys, fxs = np.where(frontier)
            frontier_set = set(zip(fxs.tolist(), fys.tolist()))
            seen = set()
            for pt in frontier_set:
                if pt in seen:
                    continue
                comp = []
                q = collections.deque([pt])
                seen.add(pt)
                while q:
                    cx, cy = q.popleft()
                    comp.append((cx, cy))
                    for dx in (-1, 0, 1):
                        for dy in (-1, 0, 1):
                            if dx == 0 and dy == 0:
                                continue
                            nb = (cx + dx, cy + dy)
                            if nb in frontier_set and nb not in seen:
                                seen.add(nb)
                                q.append(nb)
                if len(comp) >= min_cells:
                    clusters.append((comp, len(comp)))

        targets = {}
        for comp, comp_size in clusters:
            comp_sorted = sorted(comp, key=lambda p: (p[0], p[1]))
            step = max(1, len(comp_sorted) // 5)
            anchors = comp_sorted[::step]
            if comp_sorted[-1] not in anchors:
                anchors.append(comp_sorted[-1])

            for ix, iy in anchors:
                y0, y1 = max(0, iy - search_r), min(h - 1, iy + search_r)
                x0, x1 = max(0, ix - search_r), min(w - 1, ix + search_r)
                sub_reach = reachable[y0:y1 + 1, x0:x1 + 1]
                if not np.any(sub_reach):
                    continue
                rys, rxs = np.where(sub_reach)
                gxs = x0 + rxs
                gys = y0 + rys
                d2 = (gxs - ix) ** 2 + (gys - iy) ** 2
                best_idx = int(np.argmin(d2))
                gx, gy = int(gxs[best_idx]), int(gys[best_idx])
                wx, wy = self.grid_to_world(gx, gy)
                if self._inside_maze_arena(wx, wy):
                    cell = (gx, gy)
                    if comp_size > targets.get(cell, 0):
                        targets[cell] = comp_size

        return list(targets.items())

    def find_uninspected_targets(self, reachable):
        """Find reachable free arena cells (especially 2m x 2m open rooms) not yet visually seen by the camera."""
        if not np.any(reachable) or self.last_wall_clearance is None:
            return [], []
        info = self.map_msg.info
        res = info.resolution
        stride = max(1, int(round(0.45 / res)))
        sub_reach = reachable[::stride, ::stride]
        rys, rxs = np.where(sub_reach)
        if len(rys) == 0:
            return [], []

        room_thresh_cells = float(self.get_parameter('room_clearance_threshold').value) / max(res, 1e-3)
        room_targets = []
        general_targets = []
        wc = self.last_wall_clearance

        for sy_i, sx_i in zip(rys.tolist(), rxs.tolist()):
            gx = sx_i * stride
            gy = sy_i * stride
            wx, wy = self.grid_to_world(gx, gy)
            if not self._inside_maze_arena(wx, wy):
                continue
            if self._cam_bin(wx, wy) in self.camera_seen_bins:
                continue
            clearance_cells = float(wc[gy, gx])
            if clearance_cells >= room_thresh_cells:
                # Open room cell not yet visually inspected!
                if all(math.dist((wx, wy), sr) >= 2.2 for sr in self.swept_rooms):
                    room_targets.append(((gx, gy), int(clearance_cells * 2)))
            elif clearance_cells >= 4.0:
                general_targets.append(((gx, gy), 6))

        return room_targets, general_targets

    def exploration_path(self, planner, start, targets, prefer_bonus=0.0):
        minimum = float(self.get_parameter('min_goal_distance').value)
        resolution = self.map_msg.info.resolution
        target_weights = {
            p: size for p, size in targets
            if p != start and math.dist(start, p) * resolution >= minimum
        }
        if not target_weights:
            # Allow closer targets (>= 0.35 m) if nothing far remains
            target_weights = {
                p: size for p, size in targets
                if p != start and math.dist(start, p) * resolution >= 0.35
            }
        if not target_weights:
            return []

        queue = [(0.0, start)]
        costs = {start: 0.0}
        parent = {}
        reached = {}
        min_reached_cost = float('inf')
        max_extra_cost = 6.0 / max(resolution, 1e-3)
        while queue and len(reached) < len(target_weights):
            cost, current = heapq.heappop(queue)
            if cost > costs[current]:
                continue
            if reached and cost > min_reached_cost + max_extra_cost:
                break
            if current in target_weights and current not in reached:
                reached[current] = cost
                if cost < min_reached_cost:
                    min_reached_cost = cost
                if len(reached) == len(target_weights):
                    break
            for nxt, step_cost in planner.neighbors(current):
                new_cost = cost + step_cost
                if new_cost < costs.get(nxt, float('inf')):
                    costs[nxt] = new_cost
                    parent[nxt] = current
                    heapq.heappush(queue, (new_cost, nxt))

        if not reached:
            return []

        def score(cell):
            travel_m = reached[cell] * resolution
            wx, wy = self.grid_to_world(*cell)
            visited_pen = 5.0 if self._visited_key(wx, wy) in self.visited_cells else 0.0
            size_bonus = min(3.0, target_weights[cell] * 0.05) + prefer_bonus
            return travel_m + visited_pen - size_bonus

        best_goal = min(reached.keys(), key=score)
        path = [best_goal]
        cur = best_goal
        while cur in parent:
            cur = parent[cur]
            path.append(cur)
        return path[::-1]

    def _blacklist_goal(self, now):
        if self.goal_world is not None:
            duration = float(self.get_parameter('blacklist_duration').value)
            self.blacklist.append((self.goal_world, now + duration))
        self.goal_world = None

    def _now(self):
        return self.get_clock().now().nanoseconds / 1e9

    def _filter_blacklist(self, targets, radius):
        if not self.blacklist:
            return targets
        return [
            (p, sz) for p, sz in targets
            if all(math.dist(self.grid_to_world(*p), old) >= radius for old, _ in self.blacklist)
        ]

    def select_exploration_path(self, planner, raw_grid, safe_grid, start, position):
        now = self._now()
        resolution = self.map_msg.info.resolution
        self.visited_cells.add(self._visited_key(*position))
        self.blacklist = [(p, exp) for p, exp in self.blacklist if exp > now]
        reached_radius = float(self.get_parameter('goal_reached_radius').value)

        # 1. Check active goal FIRST without re-running expensive frontier search!
        if self.goal_world is not None:
            dist_euclid = math.dist(position, self.goal_world)
            if dist_euclid <= reached_radius:
                # Reached cleanly -> clear goal WITHOUT blacklisting so adjacent doorways stay open
                self.goal_world = None
            else:
                goal_cell = self._nearest_free_start(
                    planner, raw_grid, self.world_to_grid(*self.goal_world)
                )
                path = planner.plan(start, goal_cell) if goal_cell is not None else []
                timeout = float(self.get_parameter('goal_timeout').value)
                if len(path) > 1:
                    path_len_m = len(path) * resolution
                    if path_len_m < self.goal_best_path_m - 0.15:
                        self.goal_best_path_m = path_len_m
                        self.goal_progress_time = now
                    if (now - self.goal_progress_time < timeout) and (now - self.goal_set_time < 95.0):
                        return path
                self._blacklist_goal(now)

        # 2. Need a new goal -> compute reachable mask ONCE in C++ OpenCV (< 0.5 ms)
        reachable = self._reachable_mask(safe_grid, start)
        if not np.any(reachable):
            return []

        frontiers = self.find_frontiers(raw_grid, reachable)
        room_targets, general_unseen = self.find_uninspected_targets(reachable)
        bl_radius = float(self.get_parameter('blacklist_radius').value)

        # 2a. Prioritize nearby uninspected 2m x 2m open rooms (solves 360-LiDAR mapping rooms without forward camera look)
        room_cands = self._filter_blacklist(room_targets, bl_radius)
        front_cands = self._filter_blacklist(frontiers, bl_radius)

        room_path = self.exploration_path(planner, start, room_cands) if room_cands else []
        front_path = self.exploration_path(planner, start, front_cands) if front_cands else []

        chosen_path = []
        goal_kind = 'frontier'
        if room_path and (not front_path or len(room_path) * resolution <= min(6.0, len(front_path) * resolution + 2.0)):
            chosen_path = room_path
            goal_kind = 'uninspected room'
        elif front_path:
            chosen_path = front_path
            goal_kind = 'frontier'

        # 2b. Fallback: uninspected free corridor/pocket cells not yet seen by forward camera
        if not chosen_path and general_unseen:
            gen_cands = self._filter_blacklist(general_unseen, bl_radius)
            chosen_path = self.exploration_path(planner, start, gen_cands)
            goal_kind = 'visual coverage'

        # 2c. Last resort: if blacklist suppressed remaining valid targets, clear stale blacklist and retry once
        if not chosen_path and self.blacklist and (frontiers or room_targets or general_unseen):
            self.blacklist.clear()
            if room_targets:
                chosen_path = self.exploration_path(planner, start, room_targets)
                goal_kind = 'uninspected room'
            if not chosen_path and frontiers:
                chosen_path = self.exploration_path(planner, start, frontiers)
                goal_kind = 'frontier'
            if not chosen_path and general_unseen:
                chosen_path = self.exploration_path(planner, start, general_unseen)
                goal_kind = 'visual coverage'

        # 2d. Dead-end doorway pinch recovery: relax inflation slightly + carve drone's own safe breadcrumbs
        if not chosen_path and len(self.breadcrumb_trail) >= 2:
            threshold = int(self.get_parameter('occupied_threshold').value)
            occupied = raw_grid >= threshold
            unknown = raw_grid < 0
            wc = self.last_wall_clearance
            if wc is not None:
                esc_grid = np.where(unknown | occupied | (wc * resolution <= 0.10), 100, 0).astype(np.uint8)
                esc_grid = self._carve_breadcrumbs(esc_grid, radius_m=0.12)
                if self._inside_maze_arena(*position):
                    esc_grid = self._apply_arena_geofence(esc_grid)
                esc_planner = AStarPlanner(esc_grid, wc)
                esc_start = self._nearest_free_start(esc_planner, raw_grid, start, allow_occupied=True)
                if esc_start is not None:
                    esc_reach = self._reachable_mask(esc_grid, esc_start)
                    esc_frontiers = self.find_frontiers(raw_grid, esc_reach)
                    esc_rooms, esc_gen = self.find_uninspected_targets(esc_reach)
                    chosen_path = (
                        self.exploration_path(esc_planner, esc_start, esc_frontiers)
                        or self.exploration_path(esc_planner, esc_start, esc_rooms)
                        or self.exploration_path(esc_planner, esc_start, esc_gen)
                    )
                    if chosen_path:
                        goal_kind = 'pinch-recovery frontier'

        if len(chosen_path) > 1:
            self.goal_world = self.grid_to_world(*chosen_path[-1])
            self.goal_best_path_m = len(chosen_path) * resolution
            self.goal_progress_time = now
            self.goal_set_time = now
            self.get_logger().info(
                f'New {goal_kind} goal: ({self.goal_world[0]:.2f}, {self.goal_world[1]:.2f}) '
                f'path={self.goal_best_path_m:.1f}m'
            )
        return chosen_path

    def _publish_single_waypoint(self, wx, wy, status):
        empty = Path()
        if self.map_msg is not None:
            empty.header.frame_id = self.map_msg.header.frame_id
        empty.header.stamp = self.get_clock().now().to_msg()
        self.path_pub.publish(empty)

        wp = PoseStamped()
        wp.header.frame_id = self.map_msg.header.frame_id
        wp.header.stamp = self.get_clock().now().to_msg()
        wp.pose.position.x = float(wx)
        wp.pose.position.y = float(wy)
        wp.pose.position.z = float(self.get_parameter('flight_altitude').value)
        wp.pose.orientation.w = 1.0
        self.waypoint_pub.publish(wp)
        self.publish_status(status)

    def publish_path(self, cells):
        world_pts = [self.grid_to_world(gx, gy) for gx, gy in cells]
        self.publish_world_path(world_pts)

    def publish_world_path(self, world_pts):
        path_msg = Path()
        path_msg.header.frame_id = self.map_msg.header.frame_id
        path_msg.header.stamp = self.get_clock().now().to_msg()
        altitude = float(self.get_parameter('flight_altitude').value)
        for wx, wy in world_pts:
            pose = PoseStamped()
            pose.header = path_msg.header
            pose.pose.position.x = float(wx)
            pose.pose.position.y = float(wy)
            pose.pose.position.z = altitude
            pose.pose.orientation.w = 1.0
            path_msg.poses.append(pose)
        self.path_pub.publish(path_msg)
        if len(path_msg.poses) > 1:
            # Bend-aware lookahead up to 16 cells (0.80 m) on straightaways, stopping before >28 deg turns
            max_idx = min(16, len(path_msg.poses) - 1)
            chosen_idx = max_idx
            p0 = path_msg.poses[0].pose.position
            p1 = path_msg.poses[min(3, len(path_msg.poses) - 1)].pose.position
            h0 = math.atan2(p1.y - p0.y, p1.x - p0.x)
            for idx in range(4, max_idx + 1):
                pa = path_msg.poses[idx - 2].pose.position
                pb = path_msg.poses[idx].pose.position
                hi = math.atan2(pb.y - pa.y, pb.x - pa.x)
                diff = abs(math.atan2(math.sin(hi - h0), math.cos(hi - h0)))
                if diff > math.radians(28.0):
                    chosen_idx = max(3, idx - 1)
                    break
            self.waypoint_pub.publish(path_msg.poses[max(1, chosen_idx)])

    def _carve_breadcrumbs(self, grid_arr, radius_m=0.16, include_entry=False):
        """Mark the drone's own safe flight breadcrumbs as guaranteed traversable."""
        h, w = grid_arr.shape
        out = grid_arr.copy()
        res = self.map_msg.info.resolution
        r_cells = max(2, int(round(radius_m / res)))
        pts = list(self.breadcrumb_trail)
        if include_entry and self.entry_position is not None:
            pts.insert(0, self.entry_position)
        for i in range(len(pts)):
            x0, y0 = pts[i]
            if i + 1 < len(pts):
                x1, y1 = pts[i + 1]
                steps = max(1, int(math.ceil(math.dist((x0, y0), (x1, y1)) / (res * 0.8))))
            else:
                x1, y1 = x0, y0
                steps = 1
            for s in range(steps + 1):
                t = s / float(steps)
                gx, gy = self.world_to_grid(x0 + t * (x1 - x0), y0 + t * (y1 - y0))
                if 0 <= gx < w and 0 <= gy < h:
                    ya, yb = max(0, gy - r_cells), min(h, gy + r_cells + 1)
                    xa, xb = max(0, gx - r_cells), min(w, gx + r_cells + 1)
                    out[ya:yb, xa:xb] = 0
        if include_entry and self.entry_position is not None:
            ex, ey = self.world_to_grid(*self.entry_position)
            er = max(3, int(round(0.35 / res)))
            if 0 <= ex < w and 0 <= ey < h:
                out[max(0, ey - er):min(h, ey + er + 1), max(0, ex - er):min(w, ex + er + 1)] = 0
        return out

    def _plan_return_path(self, start, raw_grid, safe_grid, target_world):
        """Fast centerline-weighted return A* with bounded breadcrumb-carved fallback (<50 ms)."""
        def try_astar(grid_arr, clearance_arr, start_cell, cell_penalty=None):
            pl = AStarPlanner(grid_arr, wall_clearance=clearance_arr, cell_penalty=cell_penalty)
            sc = self._nearest_free_start(pl, raw_grid, start_cell, allow_occupied=True)
            if sc is None:
                return [], float('inf')
            target_cell = self.world_to_grid(*target_world)
            tc = self._nearest_free_start(pl, raw_grid, target_cell, allow_occupied=True)
            if tc is not None:
                direct = pl.plan(sc, tc)
                if len(direct) > 1:
                    return direct, math.dist(self.grid_to_world(*tc), target_world)
            return [], float('inf')

        def bounded_dijkstra(grid_arr, clearance_arr, start_cell, max_expansions=18000):
            pl = AStarPlanner(grid_arr, wall_clearance=clearance_arr)
            sc = self._nearest_free_start(pl, raw_grid, start_cell, allow_occupied=True)
            if sc is None:
                return [], float('inf')
            queue = [(0.0, sc)]
            costs = {sc: 0.0}
            parent = {}
            best_cell = sc
            best_dist = math.dist(self.grid_to_world(*sc), target_world)
            expanded = 0
            while queue and expanded < max_expansions:
                cost, cur = heapq.heappop(queue)
                if cost > costs[cur]:
                    continue
                expanded += 1
                d = math.dist(self.grid_to_world(*cur), target_world)
                if d < best_dist:
                    best_dist = d
                    best_cell = cur
                    if best_dist <= 0.35:
                        break
                for nxt, step_cost in pl.neighbors(cur):
                    nc = cost + step_cost
                    if nc < costs.get(nxt, float('inf')):
                        costs[nxt] = nc
                        parent[nxt] = cur
                        heapq.heappush(queue, (nc, nxt))
            if best_cell == sc:
                return [], best_dist
            path = [best_cell]
            cur = best_cell
            while cur in parent:
                cur = parent[cur]
                path.append(cur)
            return path[::-1], best_dist

        # 1. Fast primary A* on standard safe_grid (centerline-weighted)
        path1, dist1 = try_astar(safe_grid, self.last_wall_clearance, start)
        if len(path1) > 1 and dist1 <= 0.75:
            return path1

        # 2. Fast breadcrumb-carved A* on known-space + safe flight trail (NEVER opens 120k unknown cells!)
        resolution = self.map_msg.info.resolution
        threshold = int(self.get_parameter('occupied_threshold').value)
        occupied = raw_grid >= threshold
        unknown = raw_grid < 0
        clearance = self.last_wall_clearance
        if clearance is None:
            padded = np.pad(~occupied, 1, constant_values=False)
            clearance = distance_transform_edt(padded)[1:-1, 1:-1]
        bc_grid = np.where(unknown | occupied | (clearance * resolution <= 0.11), 100, 0).astype(np.uint8)
        bc_grid = self._carve_breadcrumbs(bc_grid, radius_m=0.16, include_entry=True)
        # Ensure drone's current cell is connected to nearest breadcrumb
        sx, sy = start
        h, w = bc_grid.shape
        if 0 <= sx < w and 0 <= sy < h:
            bc_grid[max(0, sy - 2):min(h, sy + 3), max(0, sx - 2):min(w, sx + 3)] = 0

        path2, dist2 = try_astar(bc_grid, clearance, start)
        if len(path2) > 1 and dist2 <= 0.85:
            return path2

        # 3. Bounded Dijkstra on bc_grid (guaranteed < 100 ms)
        path3, dist3 = bounded_dijkstra(bc_grid, clearance, start, max_expansions=18000)
        if len(path3) > 1:
            return path3
        return path1 if len(path1) > 1 else []

    def _nearest_free_start(self, planner, raw_grid, start, allow_occupied=False):
        if planner.is_free(start):
            return start
        sx, sy = start
        threshold = int(self.get_parameter('occupied_threshold').value)
        if not (0 <= sx < planner.width and 0 <= sy < planner.height):
            return None
        if not allow_occupied and raw_grid[sy, sx] >= threshold:
            return None
        max_cells = max(3, int(math.ceil((float(self.get_parameter('inflation_radius').value) + 0.20) / self.map_msg.info.resolution)))
        best = None
        best_dist = float('inf')
        for dy in range(-max_cells, max_cells + 1):
            for dx in range(-max_cells, max_cells + 1):
                cand = (sx + dx, sy + dy)
                if planner.is_free(cand):
                    d = dx * dx + dy * dy
                    if d < best_dist:
                        best_dist = d
                        best = cand
        return best

    def _maybe_run_room_sweep(self, position, yaw, start):
        """Perform a crisp 360-deg in-place visual sweep the first time the drone enters a 2m x 2m open room."""
        if not bool(self.get_parameter('enable_room_sweep').value):
            return False
        now = self._now()
        if self.sweep_active:
            if self.sweep_last_yaw is not None:
                dyaw = abs(math.atan2(
                    math.sin(yaw - self.sweep_last_yaw),
                    math.cos(yaw - self.sweep_last_yaw)
                ))
                self.sweep_accum_yaw += dyaw
            self.sweep_last_yaw = yaw
            max_dur = float(self.get_parameter('room_sweep_duration').value)
            if self.sweep_accum_yaw >= (2.0 * math.pi - 0.25) or (now - self.sweep_start_time) >= max_dur:
                self.sweep_active = False
                self.sweep_last_yaw = None
                self.sweep_accum_yaw = 0.0
                self.swept_rooms.append(position)
                self.get_logger().info(
                    f'Completed 360° visual sweep in room at ({position[0]:.2f}, {position[1]:.2f})'
                )
                return False
            self.clear_path('VISUAL_SWEEP')
            return True

        # Check if drone is currently inside a wide open room (clearance >= 0.62 m -> impossible in 1.0 m corridor)
        if self.last_wall_clearance is None or not self._inside_maze_arena(*position):
            return False
        gx, gy = start
        res = self.map_msg.info.resolution
        clearance_m = float(self.last_wall_clearance[gy, gx]) * res
        room_thresh = float(self.get_parameter('room_clearance_threshold').value)
        if clearance_m >= room_thresh and all(math.dist(position, sr) >= 2.5 for sr in self.swept_rooms):
            self.sweep_active = True
            self.sweep_start_time = now
            self.sweep_last_yaw = yaw
            self.sweep_accum_yaw = 0.0
            self.get_logger().info(
                f'Entered open room at ({position[0]:.2f}, {position[1]:.2f}) (clr={clearance_m:.2f}m) -> starting 360° visual sweep'
            )
            self.clear_path('VISUAL_SWEEP')
            return True
        return False

    def planning_callback(self):
        if self.map_msg is None:
            self.clear_path('WAITING_FOR_MAP')
            return
        pose = self.get_drone_pose()
        if pose is None:
            self.clear_path('WAITING_FOR_TF')
            return
        px, py, yaw = pose
        position = (px, py)
        if self.entry_position is None and self.mission_state in ('INIT', 'TAKEOFF'):
            self.entry_position = position
        if self.mission_state not in ('EXPLORE', 'RETURN_EXIT'):
            self.clear_path('IDLE')
            return

        if self.entry_position is None:
            self.entry_position = (0.0, 0.0)

        trigger_y = float(self.get_parameter('entrance_trigger_y').value)
        if position[1] >= trigger_y:
            self.entered_maze = True

        if (
            self.mission_state == 'EXPLORE'
            and bool(self.get_parameter('use_entrance_override').value)
            and not self.entered_maze
            and position[1] < trigger_y
        ):
            self._record_breadcrumb(px, py)
            self._publish_single_waypoint(
                float(self.get_parameter('entrance_target_x').value),
                float(self.get_parameter('entrance_target_y').value),
                'ENTERING_MAZE',
            )
            return

        info = self.map_msg.info
        raw_grid = np.asarray(self.map_msg.data, dtype=np.int16).reshape((info.height, info.width))
        safe_grid = self.inflate_obstacles(raw_grid)

        if self.mission_state == 'EXPLORE':
            self._update_visual_coverage(raw_grid, px, py, yaw)
            self._record_breadcrumb(px, py)
            if self._inside_maze_arena(*position):
                safe_grid = self._apply_arena_geofence(safe_grid)

        planner = AStarPlanner(safe_grid, self.last_wall_clearance)
        start = self._nearest_free_start(
            planner, raw_grid, self.world_to_grid(*position),
            allow_occupied=(self.mission_state == 'RETURN_EXIT')
        )

        if start is None:
            if self.mission_state == 'RETURN_EXIT':
                dist_to_entry = math.dist(position, self.entry_position)
                if dist_to_entry <= 0.18:
                    self.clear_path('EXIT_REACHED')
                    return
                if dist_to_entry <= 0.65:
                    self._publish_single_waypoint(
                        self.entry_position[0], self.entry_position[1], 'RETURNING_TO_EXIT'
                    )
                    return
                path = self._plan_return_path(self.world_to_grid(*position), raw_grid, safe_grid, self.entry_position)
                if len(path) > 1:
                    self.publish_path(path)
                    self.publish_status('RETURNING_TO_EXIT')
                    return
            self.clear_path('START_BLOCKED')
            return

        if self.mission_state == 'RETURN_EXIT':
            dist_to_entry = math.dist(position, self.entry_position)
            if dist_to_entry <= 0.18:
                self.clear_path('EXIT_REACHED')
                return
            if dist_to_entry <= 0.65:
                self._publish_single_waypoint(
                    self.entry_position[0], self.entry_position[1], 'RETURNING_TO_EXIT'
                )
                return
            now = self._now()
            need_replan = (
                len(self.return_path_world) <= 1
                or (now - self.last_return_plan_time) >= 3.0
            )
            if not need_replan and self.return_path_world:
                # Replan early only if drone drifted > 0.45 m off cached world-coordinate return path
                dists = [math.dist(position, wp) for wp in self.return_path_world]
                best_i = int(np.argmin(dists))
                if dists[best_i] > 0.45 or best_i >= len(self.return_path_world) - 2:
                    need_replan = True
                else:
                    self.return_path_world = self.return_path_world[best_i:]
            if need_replan:
                path = self._plan_return_path(start, raw_grid, safe_grid, self.entry_position)
                if len(path) <= 1:
                    self.return_path_world = []
                    self.clear_path('RETURN_PATH_BLOCKED')
                    return
                self.return_path_world = [self.grid_to_world(cx, cy) for cx, cy in path]
                self.last_return_plan_time = now
            self.publish_world_path(self.return_path_world)
            self.publish_status('RETURNING_TO_EXIT')
        elif self.mission_state == 'EXPLORE':
            if self._maybe_run_room_sweep(position, yaw, start):
                return
            path = self.select_exploration_path(planner, raw_grid, safe_grid, start, position)
            if len(path) <= 1:
                self.clear_path('NO_REACHABLE_FRONTIER')
                return
            self.publish_path(path)
            self.publish_status('EXPLORING')


def main(args=None):
    rclpy.init(args=args)
    node = PathPlanningNode()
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
