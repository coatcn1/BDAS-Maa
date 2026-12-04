from __future__ import annotations

import json
import os
import time
import traceback
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

try:
    from ..foreground_guard import require_game_foreground
    from ..task_reporting import record_failure_reason
except ImportError:  # AgentServer imports realtime as a top-level package.
    from foreground_guard import require_game_foreground
    from task_reporting import record_failure_reason

from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_action import CustomAction

from .chart_repository import ChartResolution, LocalChartRepository
from .live_session import reset_live_run, update_live_run
from .song_identity import SongIdentity, UNKNOWN_SONG_ID, identify_song
from .song_title_ocr import recognize_song_title


DIFFICULTY_TARGETS = {
    "Easy": (715, 545),
    "Normal": (827, 545),
    "Hard": (940, 545),
    "Expert": (1051, 545),
    "Special": (1180, 545),
}
SONG_LEVEL_ROI = (1194, 448, 52, 38)
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _normalized_digit(mask: np.ndarray) -> np.ndarray | None:
    ys, xs = np.where(mask > 0)
    if not len(xs):
        return None
    cropped = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    height, width = cropped.shape
    scale = min(24.0 / height, 16.0 / width)
    target_width = max(1, int(round(width * scale)))
    target_height = max(1, int(round(height * scale)))
    resized = cv2.resize(
        cropped,
        (target_width, target_height),
        interpolation=cv2.INTER_NEAREST,
    )
    normalized = np.zeros((32, 24), dtype=np.uint8)
    top = (32 - target_height) // 2
    left = (24 - target_width) // 2
    normalized[top:top + target_height, left:left + target_width] = resized
    return normalized


@lru_cache(maxsize=1)
def _digit_prototypes() -> dict[int, tuple[np.ndarray, ...]]:
    fonts = (
        cv2.FONT_HERSHEY_SIMPLEX,
        cv2.FONT_HERSHEY_DUPLEX,
        cv2.FONT_HERSHEY_COMPLEX,
        cv2.FONT_HERSHEY_TRIPLEX,
        cv2.FONT_HERSHEY_COMPLEX_SMALL,
    )
    prototypes: dict[int, list[np.ndarray]] = {digit: [] for digit in range(10)}
    for digit in range(10):
        for font in fonts:
            for scale in (0.65, 0.75, 0.85, 0.95, 1.05):
                for thickness in (1, 2, 3):
                    canvas = np.zeros((48, 40), dtype=np.uint8)
                    cv2.putText(
                        canvas,
                        str(digit),
                        (2, 38),
                        font,
                        scale,
                        255,
                        thickness,
                        cv2.LINE_AA,
                    )
                    normalized = _normalized_digit(
                        np.where(canvas > 80, 255, 0).astype(np.uint8)
                    )
                    if normalized is not None:
                        prototypes[digit].append(normalized)
    return {digit: tuple(values) for digit, values in prototypes.items()}


def _digit_shape_scores(glyph: np.ndarray) -> list[tuple[float, int]]:
    query = _normalized_digit(glyph)
    if query is None:
        return []
    query_distance = cv2.distanceTransform(
        (query == 0).astype(np.uint8), cv2.DIST_L2, 3
    )
    scores: list[tuple[float, int]] = []
    for digit, prototypes in _digit_prototypes().items():
        best = float("inf")
        for prototype in prototypes:
            prototype_distance = cv2.distanceTransform(
                (prototype == 0).astype(np.uint8), cv2.DIST_L2, 3
            )
            score = float(
                (
                    query_distance[prototype > 0].mean()
                    + prototype_distance[query > 0].mean()
                )
                / 2.0
            )
            best = min(best, score)
        scores.append((best, digit))
    return sorted(scores)


def read_song_level(
    image,
    roi: tuple[int, int, int, int] = SONG_LEVEL_ROI,
) -> int | None:
    """Read the selected chart level using a strict local shape classifier."""
    if not isinstance(image, np.ndarray) or image.ndim != 3:
        return None
    x, y, width, height = map(int, roi)
    if image.shape[0] < y + height or image.shape[1] < x + width:
        return None
    gray = cv2.cvtColor(image[y:y + height, x:x + width], cv2.COLOR_BGR2GRAY)
    mask = np.where(gray < 140, 255, 0).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    glyphs: list[tuple[int, np.ndarray]] = []
    for component in range(1, count):
        left, top, glyph_width, glyph_height, area = map(
            int, stats[component]
        )
        if not (
            3 <= glyph_width <= 20
            and 10 <= glyph_height <= 28
            and 20 <= area <= 260
        ):
            continue
        glyphs.append((
            left,
            mask[top:top + glyph_height, left:left + glyph_width],
        ))
    glyphs.sort(key=lambda item: item[0])
    if not 1 <= len(glyphs) <= 2:
        return None
    digits: list[int] = []
    for _, glyph in glyphs:
        scores = _digit_shape_scores(glyph)
        if len(scores) < 2:
            return None
        (best_score, digit), (runner_up, _) = scores[:2]
        score_margin = runner_up - best_score
        score_ratio = runner_up / max(best_score, 0.05)
        # 小字号 8 与 6 的距离比接近；绝对形状距离足够小且保有差值时，
        # 不再额外用比例否决。较差形状仍必须同时满足比例与差值门槛。
        if (
            best_score > 0.65
            or score_margin < 0.04
            or (score_ratio < 1.22 and best_score > 0.35)
        ):
            return None
        digits.append(digit)
    level = int("".join(str(digit) for digit in digits))
    return level if 5 <= level <= 40 else None


def resolve_chart_for_selected_song(
    song_id: str,
    difficulty: str,
    song_level: int | None,
    song_title: str | None,
) -> ChartResolution:
    try:
        return LocalChartRepository(
            PROJECT_ROOT / "resource" / "charts"
        ).resolve(
            song_id,
            difficulty,
            level=song_level,
            title=song_title,
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return ChartResolution(
            None,
            f"local chart repository invalid: {type(exc).__name__}: {exc}",
        )


def _should_retry_song_identity(resolution: ChartResolution) -> bool:
    if resolution.selection is not None:
        return False
    reason = str(resolution.reason).casefold()
    return any(
        marker in reason
        for marker in (
            "ambiguous",
            "selected song level does not match",
            "song fingerprint is unknown",
            "song title is not confirmed",
        )
    )


def song_selection_visible(image: np.ndarray) -> bool:
    """用标准选曲页的大圆按钮布局确认页面，不读取歌曲身份。"""
    if image.shape[:2] != (720, 1280):
        return False
    gray = cv2.cvtColor(image[490:595, 650:1250], cv2.COLOR_BGR2GRAY)
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, 1, 80,
        param1=100, param2=24, minRadius=35, maxRadius=49,
    )
    if circles is None:
        return False
    # Special 不可用时允许缺一枚；总览页的小圆按钮与综合力文字
    # 不满足这里的尺寸、行位置和间距，不能冒充标准难度选择页。
    matched = sum(
        any(abs(cx + 650 - x) <= 12 and abs(cy + 490 - y) <= 15
            for cx, cy, _radius in circles[0])
        for x, y in DIFFICULTY_TARGETS.values()
    )
    return matched >= 4


def selected_difficulty(
    image,
    targets: dict[str, tuple[int, int]] = DIFFICULTY_TARGETS,
) -> str | None:
    """Return the coloured difficulty button on the 1280x720 song screen."""
    if targets == DIFFICULTY_TARGETS and not song_selection_visible(image):
        return None
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    scores = {}
    for name, (x, y) in targets.items():
        roi = hsv[max(0, y - 30):y + 20, max(0, x - 25):x + 25]
        scores[name] = float(roi[:, :, 1].mean()) if roi.size else 0.0
    winner = max(scores, key=scores.get)
    return winner if scores[winner] >= 50.0 else None


@AgentServer.custom_action("RealtimeDifficultySelect")
class RealtimeDifficultySelect(CustomAction):
    """Select and confirm difficulty before the start button can be clicked."""

    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        return self._run(context, argv)

    def run_for_cooperative(self, context, argv, *, capture, can_select, initial_image,
                            wait_for_button, transition_errors):
        """协力复用现有截图观察转场，按钮缺失时仅实读当前难度。"""
        return self._run(context, argv, capture=capture, can_select=can_select,
                         initial_image=initial_image, wait_for_button=wait_for_button,
                         transition_errors=transition_errors)

    def _run(self, context, argv, *, capture=None, can_select=None, initial_image=None,
             wait_for_button=None, transition_errors=()) -> bool:
        try:
            params = json.loads(argv.custom_action_param or "{}")
            requested = str(params.get("difficulty", "Easy"))
            if requested not in DIFFICULTY_TARGETS:
                raise ValueError(f"unsupported difficulty: {requested}")
            attempts = int(params.get("max_attempts", 3))
            if context.tasker.stopping:
                return True
            track_live_run = bool(params.get("track_live_run", True))
            identity_read = bool(params.get("identity_read", True))
            if track_live_run and capture is None:
                reset_live_run(
                    mode=str(params.get("mode", "realtime")),
                    difficulty=requested,
                    requested_difficulty=requested,
                    profile_name=params.get("profile_name"),
                    expected_note_speed=params.get("note_speed"),
                    debug_recording=bool(params.get("debug_recording", False)),
                )
            elif track_live_run:
                update_live_run(debug_recording=bool(params.get("debug_recording", False)))
            controller = context.tasker.controller
            capture_frame = capture or (lambda: controller.post_screencap().wait().get())
            last_image = initial_image
            configured_targets = params.get("difficulty_targets", DIFFICULTY_TARGETS)
            targets = {
                str(name): tuple(int(value) for value in point)
                for name, point in configured_targets.items()
            }
            fallback_value = params.get("fallback_difficulties", [])
            if not isinstance(fallback_value, list):
                raise ValueError("fallback_difficulties must be a list")
            candidates = [requested]
            for value in fallback_value:
                candidate = str(value)
                if candidate not in targets:
                    raise ValueError(f"missing difficulty target: {candidate}")
                if candidate not in candidates:
                    candidates.append(candidate)
            if requested not in targets:
                raise ValueError(f"missing difficulty target: {requested}")
            level_roi = tuple(
                int(value)
                for value in params.get("song_level_roi", SONG_LEVEL_ROI)
            )
            title_roi_value = params.get("song_title_roi")
            title_roi = (
                tuple(int(value) for value in title_roi_value)
                if title_roi_value is not None else None
            )
            use_song_identity = bool(params.get("song_identity", True))
            last_recognized = None
            for candidate_index, effective in enumerate(candidates):
                target = targets[effective]
                for attempt in range(1, attempts + 1):
                    if context.tasker.stopping:
                        return True
                    if params.get("mode") == "medley":
                        # 组曲随机选曲后再次核对页面，防止中途退回总览时
                        # 仍向成员卡或综合力区域发送标准难度坐标。
                        before = controller.post_screencap().wait().get()
                        if not song_selection_visible(before):
                            raise RuntimeError("当前不是歌曲选择页，停止组曲难度输入")
                    before = last_image if capture is not None else None
                    if capture is not None and before is None:
                        before = capture_frame()
                    read_only = before is not None and not can_select(before)
                    if read_only and selected_difficulty(before, targets) != effective:
                        before = wait_for_button(before)
                        read_only = False
                    if read_only:
                        image = before
                    else:
                        # 协力截图回调可能执行嵌套任务，旧反向代理不能跨回调用于输入。
                        controller = context.tasker.controller
                        require_game_foreground(controller)
                        if context.tasker.stopping:
                            return True
                        controller = context.tasker.controller
                        controller.post_click(*target).wait()
                        if context.tasker.stopping:
                            return True
                        time.sleep(float(params.get("verify_delay_seconds", 0.35)))
                        image = capture_frame()
                    last_image = image
                    recognized = selected_difficulty(image, targets)
                    last_recognized = recognized
                    print(
                        f"RealtimeDifficultySelect requested={requested} "
                        f"candidate={effective} target={target} "
                        f"attempt={attempt}/{attempts} recognized={recognized}",
                        flush=True,
                    )
                    if recognized != effective:
                        continue
                    if not track_live_run:
                        print(
                            "RealtimeDifficultySelect confirmed=true "
                            f"requested={requested} effective={effective} "
                            "track_live_run=false",
                            flush=True,
                        )
                        return True
                    if not identity_read:
                        # 组曲选曲页只确认请求难度与实际难度；歌曲身份留到
                        # 每一首自己的准备页或最终封面页读取。
                        update_live_run(
                            difficulty=effective,
                            prepared_for_play=False,
                        )
                        print(
                            "RealtimeDifficultySelect confirmed=true "
                            f"requested={requested} effective={effective} "
                            "identity_read=false",
                            flush=True,
                        )
                        return True
                    identity_attempts = max(
                        1,
                        int(params.get("identity_read_attempts", 4)),
                    )
                    identity_delay = max(
                        0.0,
                        float(params.get(
                            "identity_retry_delay_seconds", 0.25,
                        )),
                    )
                    identity_image = image
                    best_reading = None
                    for identity_attempt in range(1, identity_attempts + 1):
                        identity = (
                            identify_song(identity_image)
                            if use_song_identity
                            else SongIdentity(UNKNOWN_SONG_ID, "unknown")
                        )
                        song_level = read_song_level(identity_image, level_roi)
                        title_reading = None
                        try:
                            # 准备页复核随开演候选显式启用，普通启动保留原身份流程。
                            defer_title = (
                                params.get("defer_song_title_to_preparation", False)
                                and os.environ.get("MAABANGDREAM_ORDERED_STARTUP", "0") == "1"
                            )
                            if not defer_title:
                                title_reading = recognize_song_title(
                                    identity_image,
                                    **({"roi": title_roi} if title_roi is not None else {}),
                                )
                        except (OSError, ValueError, RuntimeError) as exc:
                            print(
                                "RealtimeDifficultySelect title_ocr=unavailable "
                                f"reason={type(exc).__name__}: {exc}",
                                flush=True,
                            )
                        song_title = (
                            title_reading.text
                            if title_reading is not None else None
                        )
                        chart_resolution = resolve_chart_for_selected_song(
                            identity.song_id,
                            effective,
                            song_level,
                            song_title,
                        )
                        reading_score = (
                            song_level is not None,
                            chart_resolution.selection is not None,
                            song_title is not None,
                            identity.method != "unknown",
                            float(getattr(
                                title_reading, "confidence", 0.0,
                            )),
                        )
                        if (
                            best_reading is None
                            or reading_score > best_reading[0]
                        ):
                            best_reading = (
                                reading_score,
                                identity,
                                song_level,
                                title_reading,
                                chart_resolution,
                            )
                        print(
                            "RealtimeDifficultySelect identity_read "
                            f"attempt={identity_attempt}/{identity_attempts} "
                            f"song={identity.song_id} "
                            f"song_level={song_level} "
                            f"song_title={song_title!r} "
                            f"chart_preflight={chart_resolution.reason}",
                            flush=True,
                        )
                        if song_level is not None and not _should_retry_song_identity(chart_resolution):
                            break
                        if identity_attempt >= identity_attempts:
                            break
                        if context.tasker.stopping:
                            return True
                        time.sleep(identity_delay)
                        identity_image = capture_frame()

                    assert best_reading is not None
                    (
                        _score,
                        identity,
                        song_level,
                        title_reading,
                        chart_resolution,
                    ) = best_reading
                    song_title = (
                        title_reading.text
                        if title_reading is not None else None
                    )
                    update_live_run(
                        difficulty=effective,
                        song_id=identity.song_id,
                        song_id_method=identity.method,
                        song_level=song_level,
                        song_title=song_title,
                        song_title_confidence=(
                            title_reading.confidence
                            if title_reading is not None else None
                        ),
                        prepared_for_play=True,
                    )
                    print(
                        "RealtimeDifficultySelect "
                        f"requested={requested} effective={effective} "
                        f"song={identity.song_id} method={identity.method} "
                        f"song_level={song_level} "
                        f"song_title={song_title!r} "
                        f"title_confidence={getattr(title_reading, 'confidence', None)} "
                        f"chart_preflight={chart_resolution.reason}",
                        flush=True,
                    )
                    return True
                if candidate_index + 1 < len(candidates):
                    print(
                        "RealtimeDifficultySelect fallback=true "
                        f"requested={requested} unavailable={effective} "
                        f"next={candidates[candidate_index + 1]}",
                        flush=True,
                    )
            reason = (
                "当前歌曲没有 Special 难度或 Special 按钮不可选择"
                if requested == "Special"
                else f"未能识别或切换到请求的 {requested} 难度"
            )
            if len(candidates) > 1:
                reason += "，允许的回退难度也不可选择"
            record_failure_reason(reason)
            print(
                f"RealtimeDifficultySelect failed requested={requested} "
                f"candidates={candidates} attempts={attempts} "
                f"last_recognized={last_recognized} reason={reason}",
                flush=True,
            )
            return False
        except Exception as exc:
            if isinstance(exc, transition_errors):
                raise
            if not context.tasker.stopping:
                record_failure_reason(
                    f"难度选择异常：{type(exc).__name__}: {exc}"
                )
            traceback.print_exc()
            print(f"RealtimeDifficultySelect failed={type(exc).__name__}: {exc}", flush=True)
            return False
