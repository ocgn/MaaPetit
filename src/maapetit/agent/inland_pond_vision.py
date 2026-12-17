"""鱼塘自动钓鱼白线识别兜底与鱼影细切片召回辅助模块。

本模块将经过实战验证的鱼塘视觉增强能力原生集成到 Agent 中，保持与现有
`InlandSegmenterAI` / `FishDetectorAI` 清晰解耦、线程安全且无侵入：

1. 白线与水面兜底（针对雪原石板路淡蓝白线、黄昏/雪夜暗水、对岸墙沿误判）：
   - `road_centre_line_mask()`：识别低饱和中等亮度路面带，对被路面包围的亮蓝白空洞做
     中位/最大厚度与包围度校验，并沿路面做拐角补缝。
   - `teal_water_mask()`：当语义分割水面像素不足（< 2500）时按青蓝色相范围补出水面。
   - `drop_giant_blobs()` / `drop_grass_bordered_white_line()`：剔除整片雪地大块及对岸
     紧邻绿草/高亮墙沿的伪白线连通域。
   - `guide_plan_back_to_line()`：抛竿后站立在水边离白线较远时，将「找不到线」转写为
     朝最近路面走回的 2D 引导规划。
2. 鱼影细切片补扫、蓝移校验与重心精修（针对墙影/深坑低对比鱼影与小鱼漏检）：
   - `enhance_tile_clahe()`：仅对 LAB 亮度通道做 CLAHE 局部对比度增强。
   - `blue_shift_fraction()` / `refine_fish_center_by_blue_shift()`：以鱼影蓝移占比过滤焦散
     误检，并将瞄准点从粗框中心精修到框内蓝移像素重心。
   - `detect_inland_fine_tiles()`：将水面外接框切分为 280×168 重叠小片并按离角色由近到远
     轮转补扫，每次补扫 1 片以兼顾高召回与低延迟。
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
import math
import threading

import cv2
import numpy as np
import numpy.typing as npt

from maapetit.agent.coastal_ai import FishDetection, FishDetectorAI
from maapetit.agent.img_types import Frame
from maapetit.agent.navigation.line_contour import LineContour2DPlan, _mask_hud_and_player
from maapetit.agent.tree_chopping_vision import PLAYER_TILE_CENTER_XY

# ---- 白线与青蓝水面兜底阈值 ----
_WORK_W: int = 640  # 等比缩放检测基准宽度，保证各分辨率下阈值一致

# 路面（米黄 / 藕灰 / 红砖）：B-R 不偏蓝、亮度中等、低饱和
ROAD_BD_MAX: int = 45
ROAD_V_MIN: int = 95
ROAD_V_MAX: int = 228
ROAD_S_MAX: int = 135

# 路中白线（淡蓝白 / 纯白）：高亮且略偏蓝
LINE_V_MIN: int = 226
LINE_BD_MIN: int = 15

# 青蓝色水面兜底范围（覆盖黄昏与雪夜偏暗水面）
TEAL_H_MIN: int = 78
TEAL_H_MAX: int = 116
TEAL_S_MIN: int = 70
TEAL_V_MIN: int = 45
TEAL_V_MAX: int = 215

# 拐角补缝与线宽上限（按基准宽度比例计算）
BRIDGE_RATIO: float = 0.045
LINE_THICK_MED_RATIO: float = 0.045
LINE_THICK_MAX_RATIO: float = 0.09

# 对岸墙沿/石台亮边误判过滤阈值
WALL_RIM_GREEN_MAX_RATIO: float = 0.10
WALL_RIM_RING_V_MAX: float = 135.0

# 回到白线引导参数
GUIDE_MAX_DIST_PX: float = 950.0
GUIDE_MIN_OFF_PX: float = 70.0
GUIDE_MIN_AREA: int = 260
GUIDE_MAX_TICKS: int = 80

# ---- 细切片补扫与蓝移校验阈值 ----
TILE_CONF_FISH: float = 0.15
TILE_CONF_GOLD: float = 0.42
TILE_W: int = 280
TILE_H: int = 168
TILE_OVERLAP: float = 0.25
TILE_PER_CALL: int = 1
TILE_MIN_WATER_RATIO: float = 0.03
TILE_MIN_AREA_PX: int = 96
TILE_MAX_AREA_PX: int = 10240
TILE_MIN_ASPECT: float = 0.45
TILE_MAX_ASPECT: float = 3.6
TILE_DEDUP_PX: float = 38.4

BLUE_HUE_MIN: float = 96.0
BLUE_SAT_MIN: float = 118.0
BLUE_FRAC_TILE: float = 0.06
BLUE_FRAC_STRONG: float = 0.22
TILE_MIN_CONF_SOLO: float = 0.22
BLUE_FRAC_BASE: float = 0.04
BLUE_BASE_CONF_GUARD: float = 0.45
BLUE_MIN_PIXELS: int = 38

_ELLIPSE3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_ELLIPSE5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_ELLIPSE7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
_ELLIPSE15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))

_cache_lock = threading.Lock()
_last_line_mask_key: tuple[int, int, int] | None = None
_last_line_mask: Frame | None = None
_last_hsv_key: tuple[int, int, int] | None = None
_last_hsv: Frame | None = None


def frame_content_key(im: Frame | None) -> tuple[int, int, int]:
    """用稀疏像素采样构造画面内容指纹（比内存地址更稳，帧缓冲复用也能立即失效）。"""
    if im is None or im.size == 0 or im.ndim < 2:
        return (0, 0, 0)
    return (int(im.shape[0]), int(im.shape[1]), int(im[::53, ::57].astype(np.int64).sum()))


def remember_pond_line_mask(frame: Frame, mask: Frame) -> None:
    """缓存当前帧最终白线掩膜，供同帧回线引导直接复用。"""
    global _last_line_mask_key, _last_line_mask
    key = frame_content_key(frame)
    with _cache_lock:
        _last_line_mask_key = key
        _last_line_mask = mask


def recall_pond_line_mask(frame: Frame) -> Frame | None:
    """若缓存命中当前帧内容指纹，返回已计算好的白线掩膜。"""
    key = frame_content_key(frame)
    if key == (0, 0, 0):
        return None
    with _cache_lock:
        if _last_line_mask is not None and _last_line_mask_key == key:
            return _last_line_mask
    return None


def cached_frame_hsv(bgr: Frame) -> Frame:
    """按内容指纹缓存单帧 HSV 转换，同一帧多处复用只算一次。"""
    global _last_hsv_key, _last_hsv
    key = frame_content_key(bgr)
    with _cache_lock:
        if _last_hsv is not None and _last_hsv_key == key:
            return _last_hsv
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    with _cache_lock:
        _last_hsv_key = key
        _last_hsv = hsv
    return hsv


def clear_pond_vision_caches() -> None:
    """清空本模块内部的单帧掩膜与 HSV 缓存（供测试隔离使用）。"""
    global _last_line_mask_key, _last_line_mask, _last_hsv_key, _last_hsv
    with _cache_lock:
        _last_line_mask_key = None
        _last_line_mask = None
        _last_hsv_key = None
        _last_hsv = None


def _resize_to_work(bgr: Frame) -> Frame:
    h, w = bgr.shape[:2]
    if w <= _WORK_W:
        return bgr
    scale = _WORK_W / float(w)
    return cv2.resize(bgr, (_WORK_W, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)


def _extract_hsv_and_bd(
    im: Frame,
) -> tuple[npt.NDArray[np.int16], npt.NDArray[np.int16], npt.NDArray[np.int16], npt.NDArray[np.int16]]:
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0].astype(np.int16)
    s = hsv[:, :, 1].astype(np.int16)
    v = hsv[:, :, 2].astype(np.int16)
    bd = im[:, :, 0].astype(np.int16) - im[:, :, 2].astype(np.int16)
    return h, s, v, bd


def road_centre_line_mask(bgr: Frame) -> Frame:
    """检测雪原石板路正中的淡蓝白线，返回与输入同分辨率的二值掩膜。"""
    if bgr.size == 0 or bgr.ndim != 3:
        return np.zeros((0, 0), dtype=np.uint8)
    im = _resize_to_work(bgr)
    _, ww = im.shape[:2]
    _, s, v, bd = _extract_hsv_and_bd(im)
    g = im[:, :, 1].astype(np.int16)
    r = im[:, :, 2].astype(np.int16)

    road = (
        (bd <= ROAD_BD_MAX)
        & (v >= ROAD_V_MIN)
        & (v <= ROAD_V_MAX)
        & (s <= ROAD_S_MAX)
        & (g >= r - 8)
    )
    road_u8 = cv2.morphologyEx(road.astype(np.uint8) * 255, cv2.MORPH_CLOSE, _ELLIPSE5)
    if int(np.count_nonzero(road_u8)) < 1500:
        return np.zeros(bgr.shape[:2], dtype=np.uint8)

    pale = ((v >= LINE_V_MIN) & (bd >= LINE_BD_MIN)).astype(np.uint8) * 255
    k = max(15, int(round(ww * 0.03)) | 1)
    filled = cv2.morphologyEx(
        road_u8,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)),
    )
    hole = cv2.bitwise_and(filled, cv2.bitwise_not(road_u8))

    dist = cv2.distanceTransform((hole > 0).astype(np.uint8), cv2.DIST_L2, 5)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(hole, connectivity=8)
    keep = np.zeros_like(hole)
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if area < 60 or max(bw, bh) < 0.05 * ww:
            continue
        comp = lbl == i
        dm = dist[comp]
        # 以中位厚度判线宽，避免拐角局部变宽导致整段被否决
        med = float(np.median(dm)) * 2.0
        mx = float(dm.max()) * 2.0
        if med > LINE_THICK_MED_RATIO * ww or mx > LINE_THICK_MAX_RATIO * ww:
            continue
        # 包围度检验：空洞外圈必须大部分是路面，排除路沿与雪地边界
        rad = int(max(4, round(med / 2.0 + 4.0)))
        comp_u8 = comp.astype(np.uint8) * 255
        ring = cv2.subtract(
            cv2.dilate(comp_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (rad * 2 + 1, rad * 2 + 1))),
            comp_u8,
        )
        ring_px = int(np.count_nonzero(ring))
        if ring_px == 0:
            continue
        road_share = float(np.count_nonzero(cv2.bitwise_and(ring, road_u8))) / float(ring_px)
        if road_share < 0.55:
            continue
        keep[comp] = 255

    cand = cv2.bitwise_and(keep, pale)
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, _ELLIPSE5)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, _ELLIPSE3)

    n2, lbl2, stats2, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    out = np.zeros_like(cand)
    for i in range(1, n2):
        if int(stats2[i, cv2.CC_STAT_AREA]) >= 70:
            out[lbl2 == i] = 255
    if not out.any():
        return np.zeros(bgr.shape[:2], dtype=np.uint8)

    # 拐角补缝：Z 字台阶转角白线易被阴影断开，沿路面做闭运算接续
    core = cv2.bitwise_and(out, pale)
    bridge_k = max(13, int(round(ww * BRIDGE_RATIO)) | 1)
    near_road = cv2.dilate(road_u8, _ELLIPSE7)
    joined = cv2.morphologyEx(
        core,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bridge_k, bridge_k)),
    )
    joined = cv2.bitwise_and(joined, near_road)
    out = cv2.bitwise_or(out, joined)
    out = cv2.morphologyEx(out, cv2.MORPH_OPEN, _ELLIPSE3)

    n3, lbl3, stats3, _ = cv2.connectedComponentsWithStats(out, connectivity=8)
    out2 = np.zeros_like(out)
    for i in range(1, n3):
        if int(stats3[i, cv2.CC_STAT_AREA]) >= 120:
            out2[lbl3 == i] = 255
    if not out2.any():
        return np.zeros(bgr.shape[:2], dtype=np.uint8)
    out2 = cv2.dilate(out2, _ELLIPSE3)
    return cv2.resize(out2, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)


def teal_water_mask(bgr: Frame) -> Frame:
    """按青蓝色相/饱和度提取水面兜底掩膜（覆盖黄昏与雪夜偏暗水面）。"""
    if bgr.size == 0 or bgr.ndim != 3:
        return np.zeros((0, 0), dtype=np.uint8)
    im = _resize_to_work(bgr)
    h, s, v, _ = _extract_hsv_and_bd(im)
    water = (
        (h >= TEAL_H_MIN)
        & (h <= TEAL_H_MAX)
        & (s >= TEAL_S_MIN)
        & (v >= TEAL_V_MIN)
        & (v <= TEAL_V_MAX)
    )
    m = water.astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _ELLIPSE3)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _ELLIPSE7)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = np.zeros_like(m)
    for i in range(1, n):
        if int(stats[i, cv2.CC_STAT_AREA]) >= 900:
            out[lbl == i] = 255
    if not out.any():
        return np.zeros(bgr.shape[:2], dtype=np.uint8)
    return cv2.resize(out, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)


def line_is_usable(mask: Frame | None, *, min_px: int = 700, min_span_ratio: float = 0.25) -> bool:
    """判断经典检测出的白线是否构成足够长的巡逻道，而非零散反光。"""
    if mask is None or mask.size == 0:
        return False
    total = int(np.count_nonzero(mask))
    h, w = mask.shape[:2]
    if total < min_px or total > 0.35 * h * w:
        return False
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    x0 = y0 = 10**9
    x1 = y1 = -1
    for i in range(1, n):
        if int(stats[i, cv2.CC_STAT_AREA]) < 150:
            continue
        left = int(stats[i, cv2.CC_STAT_LEFT])
        top = int(stats[i, cv2.CC_STAT_TOP])
        x0 = min(x0, left)
        y0 = min(y0, top)
        x1 = max(x1, left + int(stats[i, cv2.CC_STAT_WIDTH]))
        y1 = max(y1, top + int(stats[i, cv2.CC_STAT_HEIGHT]))
    if x1 <= x0:
        return False
    return max(x1 - x0, y1 - y0) >= min_span_ratio * max(w, h)


def drop_giant_blobs(mask: Frame, max_ratio: float = 0.10) -> Frame:
    """丢弃面积超过画面 `max_ratio` 的异常大连通域（防止整片雪地/地面被误判成白线）。"""
    if mask.size == 0:
        return mask
    h, w = mask.shape[:2]
    limit = max_ratio * float(h * w)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = mask.copy()
    for i in range(1, n):
        if int(stats[i, cv2.CC_STAT_AREA]) > limit:
            out[lbl == i] = 0
    return out


def drop_grass_bordered_white_line(line: Frame, bgr: Frame) -> Frame:
    """剔除两侧紧邻绿草或高亮墙沿的伪白线连通块（过滤对岸墙顶、石台亮边）。"""
    if line.size == 0 or bgr.size == 0 or bgr.ndim != 3 or line.shape[:2] != bgr.shape[:2]:
        return line
    n, lbl, stats, _ = cv2.connectedComponentsWithStats((line > 0).astype(np.uint8), connectivity=8)
    if n <= 1:
        return line
    hsv = cached_frame_hsv(bgr)
    hh = hsv[:, :, 0].astype(np.int16)
    ss = hsv[:, :, 1].astype(np.int16)
    vv = hsv[:, :, 2]
    out = np.zeros_like(line)
    for i in range(1, n):
        if int(stats[i, cv2.CC_STAT_AREA]) < 40:
            continue
        comp = (lbl == i).astype(np.uint8)
        ring = cv2.subtract(cv2.dilate(comp, _ELLIPSE15), cv2.dilate(comp, _ELLIPSE5))
        m = ring > 0
        total = int(np.count_nonzero(m))
        if total == 0:
            continue
        green_ratio = float(np.count_nonzero((hh[m] >= 35) & (hh[m] <= 90) & (ss[m] > 60))) / float(total)
        if green_ratio > WALL_RIM_GREEN_MAX_RATIO:
            continue
        if float(vv[m].mean()) > WALL_RIM_RING_V_MAX:
            continue
        out[lbl == i] = line[lbl == i]
    return out


def enhance_inland_pond_masks(
    bgr: Frame,
    white_line_mask: Frame,
    water_mask: Frame,
    *,
    refine_white_line_cv: bool = True,
    pond_line_fallback: bool = True,
    drop_wall_rim: bool = True,
) -> tuple[Frame, Frame]:
    """对语义分割输出叠加鱼塘场景的水面兜底、雪原石板路白线补全与对岸墙沿过滤。"""
    if bgr.size == 0 or bgr.ndim != 3:
        return white_line_mask, water_mask

    h, w = bgr.shape[:2]
    area = float(h * w)
    water = water_mask
    if pond_line_fallback and int(np.count_nonzero(water)) < 2500:
        scene_water = teal_water_mask(bgr)
        if scene_water.size and int(np.count_nonzero(scene_water)) >= 0.015 * area:
            water = cv2.bitwise_or(water, scene_water)

    line = white_line_mask
    if pond_line_fallback and refine_white_line_cv:
        scene_line = road_centre_line_mask(bgr)
        if line_is_usable(scene_line):
            base = drop_giant_blobs(line)
            line = cv2.bitwise_or(base, scene_line)
            if water.size:
                shore = cv2.erode(water, _ELLIPSE3, iterations=1)
                line = line.copy()
                line[shore > 0] = 0

    if drop_wall_rim and int(np.count_nonzero(line)) > 0:
        line = drop_grass_bordered_white_line(line, bgr)

    remember_pond_line_mask(bgr, line)
    return line, water


def guide_plan_back_to_line(
    frame: Frame,
    plan: LineContour2DPlan,
    *,
    seg_mask: Frame | None = None,
    guide_ticks: int = 0,
) -> tuple[LineContour2DPlan, int]:
    """当抛竿后站在水边导致 `plan.found=False` 时，生成朝画面中最近白线走回的引导规划。"""
    if plan.found:
        return plan, 0
    if frame.size == 0 or guide_ticks >= GUIDE_MAX_TICKS:
        return plan, guide_ticks

    mask = seg_mask if (seg_mask is not None and seg_mask.size > 0) else recall_pond_line_mask(frame)
    if mask is None:
        mask = road_centre_line_mask(frame)
    if mask.size == 0 or int(np.count_nonzero(mask)) < GUIDE_MIN_AREA:
        return plan, guide_ticks

    clean = _mask_hud_and_player(mask)
    h, w = clean.shape[:2]
    px = float(PLAYER_TILE_CENTER_XY[0]) * w / 1280.0
    py = float(PLAYER_TILE_CENTER_XY[1]) * h / 720.0

    n, lbl, stats, _ = cv2.connectedComponentsWithStats(clean, connectivity=8)
    best: tuple[float, float, float] | None = None
    for i in range(1, n):
        if int(stats[i, cv2.CC_STAT_AREA]) < GUIDE_MIN_AREA:
            continue
        x0 = int(stats[i, cv2.CC_STAT_LEFT])
        y0 = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        ys, xs = np.where(lbl[y0 : y0 + bh, x0 : x0 + bw] == i)
        if xs.size == 0:
            continue
        xs_f = xs.astype(np.float32) + float(x0)
        ys_f = ys.astype(np.float32) + float(y0)
        dd = np.hypot(xs_f - px, ys_f - py)
        k = int(np.argmin(dd))
        d = float(dd[k])
        if d > GUIDE_MAX_DIST_PX:
            continue
        if best is None or d < best[0]:
            best = (d, float(xs_f[k]), float(ys_f[k]))

    if best is None:
        return plan, guide_ticks
    dist, tx, ty = best
    if dist < GUIDE_MIN_OFF_PX:
        return plan, guide_ticks

    bearing = math.degrees(math.atan2(tx - px, max(1.0, (py - ty) / 0.75)))
    bearing = max(-178.0, min(178.0, bearing))
    guided = LineContour2DPlan(
        found=True,
        at_dead_end=False,
        bearing_deg=bearing,
        preview_bearing_deg=bearing,
        seed_xy=(tx, ty),
        target_xy=(tx, ty),
        preview_xy=(tx, ty),
        dist_to_line_px=dist,
        reach_px=max(180.0, dist),
        rear_px=int(plan.rear_px),
        mask_px=int(plan.mask_px),
    )
    return guided, guide_ticks + 1


# --------------------------------------------------------------------------- #
# 鱼影蓝移校验、重心精修与细切片 CLAHE 补扫
# --------------------------------------------------------------------------- #
def blue_shift_fraction(hsv: Frame, box: tuple[int, int, int, int]) -> float:
    """计算检测框内鱼影蓝移像素占比（色相 >= 96 且饱和度 >= 118）。"""
    h, w = hsv.shape[:2]
    x, y, bw, bh = (int(v) for v in box[:4])
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w, x + max(1, bw)), min(h, y + max(1, bh))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return 0.0
    roi = hsv[y0:y1, x0:x1]
    return float(((roi[:, :, 0] >= BLUE_HUE_MIN) & (roi[:, :, 1] >= BLUE_SAT_MIN)).mean())


def refine_fish_center_by_blue_shift(
    hsv: Frame,
    hit: FishDetection,
    *,
    player_xy: tuple[float, float] | None = None,
) -> FishDetection:
    """将鱼影瞄准中心从检测框几何中心精修至框内蓝移像素重心。"""
    h, w = hsv.shape[:2]
    x, y, bw, bh = (int(v) for v in hit.box[:4])
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w, x + max(1, bw)), min(h, y + max(1, bh))
    if x1 - x0 < 5 or y1 - y0 < 5:
        return hit
    roi = hsv[y0:y1, x0:x1]
    m = (roi[:, :, 0] >= BLUE_HUE_MIN) & (roi[:, :, 1] >= BLUE_SAT_MIN)
    if int(m.sum()) < BLUE_MIN_PIXELS:
        return hit
    ys, xs = np.nonzero(m)
    cx = float(x0) + float(xs.mean())
    cy = float(y0) + float(ys.mean())
    if abs(cx - hit.cx) < 2.0 and abs(cy - hit.cy) < 2.0:
        return hit
    dist = (
        math.hypot(cx - float(player_xy[0]), cy - float(player_xy[1]))
        if player_xy is not None
        else hit.dist_to_player
    )
    return replace(hit, cx=round(cx, 1), cy=round(cy, 1), dist_to_player=round(float(dist), 1))


def filter_and_refine_inland_detections(
    bgr: Frame,
    hits: Sequence[FishDetection],
    *,
    player_xy: tuple[float, float] | None = None,
    verify_blue: bool = True,
) -> list[FishDetection]:
    """对整帧 YOLO 命中执行鱼身重心精修，并对低分非金鱼做蓝移占比防焦散校验。"""
    if not hits or bgr.size == 0 or bgr.ndim != 3:
        return list(hits)
    hsv = cached_frame_hsv(bgr)
    out: list[FishDetection] = []
    for hit in hits:
        refined = refine_fish_center_by_blue_shift(hsv, hit, player_xy=player_xy)
        if verify_blue and (not refined.is_gold) and refined.confidence < BLUE_BASE_CONF_GUARD:
            if blue_shift_fraction(hsv, refined.box) < BLUE_FRAC_BASE:
                continue
        out.append(refined)
    return out


def enhance_tile_clahe(bgr: Frame) -> Frame:
    """对切片的 LAB 亮度通道做 CLAHE 局部对比度增强，拉出墙影/深坑里的低对比鱼影。"""
    if bgr.size == 0 or bgr.ndim != 3:
        return bgr
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_ch = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(l_ch)
    return cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2BGR)


def _water_bbox(water_mask: Frame | None, shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    h, w = int(shape[0]), int(shape[1])
    fallback = (0, int(h * 0.14), w, h)
    if water_mask is None or water_mask.size == 0 or water_mask.shape[:2] != (h, w):
        return fallback
    ys, xs = np.where(water_mask > 0)
    if xs.size < 400:
        return fallback
    pad = 20
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(w, int(xs.max()) + pad)
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(h, int(ys.max()) + pad)
    if x1 - x0 < 160 or y1 - y0 < 120:
        return fallback
    return (x0, y0, x1, y1)


def _tile_rects(
    bbox: tuple[int, int, int, int],
    frame_shape: tuple[int, ...],
    anchor: tuple[float, float] | None,
) -> list[tuple[int, int, int, int]]:
    x0, y0, x1, y1 = bbox
    _, w = int(frame_shape[0]), int(frame_shape[1])
    tw = int(min(TILE_W, max(200, w // 2)))
    th = int(min(TILE_H, max(130, int(tw * 0.60))))
    step_x = max(40, int(tw * (1.0 - TILE_OVERLAP)))
    step_y = max(40, int(th * (1.0 - TILE_OVERLAP)))
    xs = list(range(x0, max(x0 + 1, x1 - tw + 1), step_x)) or [x0]
    ys = list(range(y0, max(y0 + 1, y1 - th + 1), step_y)) or [y0]
    if xs[-1] + tw < x1:
        xs.append(max(x0, x1 - tw))
    if ys[-1] + th < y1:
        ys.append(max(y0, y1 - th))
    rects = [(x, y, min(x + tw, x1), min(y + th, y1)) for y in ys for x in xs]
    ax, ay = anchor if anchor is not None else ((x0 + x1) * 0.5, (y0 + y1) * 0.5)
    rects.sort(key=lambda r: (r[0] + r[2] - 2.0 * ax) ** 2 + (r[1] + r[3] - 2.0 * ay) ** 2)
    return rects


def _crop_mask(mask: Frame | None, rect: tuple[int, int, int, int]) -> Frame | None:
    if mask is None or mask.size == 0:
        return None
    x0, y0, x1, y1 = rect
    h, w = mask.shape[:2]
    x1 = min(x1, w)
    y1 = min(y1, h)
    if y1 <= y0 or x1 <= x0:
        return None
    return mask[y0:y1, x0:x1]


def _shift_detection(
    hit: FishDetection,
    dx: int,
    dy: int,
    player_xy: tuple[float, float],
) -> FishDetection:
    cx = float(hit.cx) + float(dx)
    cy = float(hit.cy) + float(dy)
    bx, by, bw, bh = hit.box
    dist = math.hypot(cx - float(player_xy[0]), cy - float(player_xy[1]))
    return FishDetection(
        cx=round(cx, 1),
        cy=round(cy, 1),
        box=(int(bx) + dx, int(by) + dy, int(bw), int(bh)),
        area_px=int(hit.area_px),
        confidence=float(hit.confidence),
        is_gold=bool(hit.is_gold),
        dist_to_player=round(dist, 1),
    )


def detect_inland_fine_tiles(
    fish_ai: FishDetectorAI,
    bgr: Frame,
    *,
    water_mask: Frame | None,
    hud_mask: Frame | None,
    exclude_xy: tuple[float, float] | None,
    player_xy: tuple[float, float],
    conf_fish: float,
    conf_gold: float,
    max_water_dist_px: float | None,
    cursor: int = 0,
    tiles_per_call: int = TILE_PER_CALL,
) -> tuple[list[FishDetection], int]:
    """将水面划分为 280×168 重叠小片并按离角色由近到远轮转补扫。"""
    if bgr.size == 0 or bgr.ndim != 3 or int(bgr.shape[1]) < 200:
        return [], cursor
    h, w = bgr.shape[:2]
    if water_mask is not None and water_mask.size > 0:
        water_ratio = float(np.count_nonzero(water_mask)) / float(h * w)
        if water_ratio < TILE_MIN_WATER_RATIO:
            return [], cursor

    rects = _tile_rects(_water_bbox(water_mask, bgr.shape), bgr.shape, player_xy)
    if not rects:
        return [], cursor

    start = int(cursor) % len(rects)
    picked: list[tuple[int, int, int, int]] = []
    for offset in range(len(rects)):
        cand = rects[(start + offset) % len(rects)]
        cw = _crop_mask(water_mask, cand)
        hh = max(1, cand[3] - cand[1])
        ww = max(1, cand[2] - cand[0])
        if cw is not None and int(np.count_nonzero(cw)) < 0.05 * float(hh * ww):
            continue
        picked.append(cand)
        if len(picked) >= max(1, int(tiles_per_call)):
            break
    if not picked:
        return [], cursor

    next_cursor = (rects.index(picked[-1]) + 1) % len(rects)
    hsv = cached_frame_hsv(bgr)
    tile_conf_fish = min(float(conf_fish), TILE_CONF_FISH)
    tile_conf_gold = min(float(conf_gold), TILE_CONF_GOLD)

    found: list[FishDetection] = []
    for rect in picked:
        x0, y0, x1, y1 = rect
        crop = bgr[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        crop_water = _crop_mask(water_mask, rect)
        if crop_water is not None and int(np.count_nonzero(crop_water)) < 0.05 * float(crop.shape[0] * crop.shape[1]):
            continue
        crop_exclude = (
            (float(exclude_xy[0]) - float(x0), float(exclude_xy[1]) - float(y0))
            if exclude_xy is not None
            else None
        )
        raw_hits = fish_ai.detect(
            enhance_tile_clahe(crop),
            conf_fish=tile_conf_fish,
            conf_gold=tile_conf_gold,
            min_y=0,
            max_y=int(crop.shape[0]),
            hud_mask=_crop_mask(hud_mask, rect),
            exclude_xy=crop_exclude,
            water_mask=crop_water,
            max_water_dist_px=max_water_dist_px if crop_water is not None else None,
            pier_mask=None,
            player_xy=(float(player_xy[0]) - float(x0), float(player_xy[1]) - float(y0)),
        )
        for hit in raw_hits:
            bw, bh = int(hit.box[2]), int(hit.box[3])
            if hit.area_px < TILE_MIN_AREA_PX or hit.area_px > TILE_MAX_AREA_PX:
                continue
            if bw > 0 and bh > 0:
                aspect = max(bw, bh) / float(min(bw, bh))
                if aspect > TILE_MAX_ASPECT or aspect < TILE_MIN_ASPECT:
                    continue
            shifted = _shift_detection(hit, x0, y0, player_xy)
            if not (70.0 <= float(shifted.cy) <= float(h) - 8.0):
                continue
            if not shifted.is_gold:
                frac = blue_shift_fraction(hsv, shifted.box)
                if frac < BLUE_FRAC_TILE or (shifted.confidence < TILE_MIN_CONF_SOLO and frac < BLUE_FRAC_STRONG):
                    continue
            found.append(refine_fish_center_by_blue_shift(hsv, shifted, player_xy=player_xy))
    return found, next_cursor


def merge_tile_detections(
    primary: Sequence[FishDetection],
    extra: Sequence[FishDetection],
) -> list[FishDetection]:
    """按中心距离去重合并整帧命中与切片补扫命中，保留更高置信度框。"""
    merged = list(primary)
    for hit in extra:
        dup_idx = next(
            (
                i
                for i, other in enumerate(merged)
                if abs(hit.cx - other.cx) <= TILE_DEDUP_PX and abs(hit.cy - other.cy) <= TILE_DEDUP_PX
            ),
            None,
        )
        if dup_idx is None:
            merged.append(hit)
        elif hit.confidence > merged[dup_idx].confidence:
            merged[dup_idx] = hit
    merged.sort(key=lambda d: (d.dist_to_player, -d.confidence))
    return merged
