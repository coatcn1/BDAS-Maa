from __future__ import annotations

# 日志通道是附加功能，输出故障不得改变演出、停止或清理结果。
from .optional_diagnostics import safe_print as print, safe_traceback

import json
import os
import threading
import time
import traceback
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_action import CustomAction

try:
    from ..common_recover import CommonRecover
    from ..foreground_guard import GAME_PACKAGE, foreground_package, require_game_foreground
    from ..screen_refresh import ScreenRefreshCancelled, capture_image
    from ..task_reporting import TaskProgress, record_failure_reason
except ImportError:
    from common_recover import CommonRecover
    from foreground_guard import GAME_PACKAGE, foreground_package, require_game_foreground
    from screen_refresh import ScreenRefreshCancelled, capture_image
    from task_reporting import TaskProgress, record_failure_reason

from .cooperative_friend import CooperativeFriendFlow
from .cooperative_friend_ui import CooperativeFriendUIAdapter, occupied_member_count
from .difficulty_action import RealtimeDifficultySelect, selected_difficulty
from .game_effect_settings_action import _click as _maa_click
from .vision_io import imread_unicode, imwrite_unicode
from .game_effect_settings_action import _swipe as _maa_swipe
from .live_session import (
    append_current_run_event,
    current_live_run,
    reset_live_run,
    update_live_run,
)
from .life_monitor import LifeDetector, LifeGuard, LifeStatus
from .live_visual_gate import MODE_TOGGLE_POINT, live_performance_mode_is_off
from .performance_settings_action import RealtimePerformanceSettingsGate
from .chart_repository import LocalChartRepository
from .final_cover import (
    FinalCoverResolver, FinalCoverStartupFailure, FinalCoverIdentityConflict,
    preparation_identity_is_trusted,
)
from .startup_diagnostics import CooperativeStartupRecorder, cover_diagnostic
from .room_song_entry import (RoomEntryEvidence, RoomEntryTransient, guarded_song_choice_click,
                              select_song_and_wait, rematch_backoff, wait_for_preplay_recovery_page,
                              check_preplay_connection_failed, retry_connection_failed)
from .profile_play_action import RealtimeProfilePlay
from .profile_store import (
    EnvironmentSignature,
    RealtimeProfileStore,
    engine_from_native_flag,
)
from .rehearsal_action import frame_resolution
from .native_prearm import discard_prearmed_backend
from .stamina_task import (prepare_stamina_round, allocate_flow_home, mark_uncertain, mark_stamina_settled, StaminaTaskError)
from .cooperative_network import GameNetworkGate, UidBlackholeGate
from .result_navigation import (
    RESULT_ANIMATION_SKIP_POINT,
    accelerated_back,
    handle_story_page,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEMPLATE_DIR = PROJECT_ROOT / "resource" / "image" / "cooperative"
# 与 prepare() 传给流速门禁的环境参数保持一致：这些值同时用于开局前的
# Profile 预检，避免两处硬编码漂移。
COOPERATIVE_DPI = 240
COOPERATIVE_GAME_FPS = 60
COOPERATIVE_RENDER_QUALITY = "standard"
TEMPLATE_POSITIONS = {
    "live_entry": (975, 448),
    "room_search": (565, 620),
    "search_private": (545, 493),
    "search_friend": (765, 493),
    "friend_invite_title": (175, 78),
    "private_room_title": (392, 210),
    "room_wait": (110, 58),
    "song_unspecified": (690, 612),
    "song_random": (690, 528),
    "ready_button": (1010, 575),
    "member_exit_title": (399, 158),
    "connect_failed_body": (580, 345),
    "repeat_room_title": (393, 225),
    "sss_guide_close": (856, 610),
    # 跳车：真实弹窗正文（2026-09-07 雷电录像提取）。
    "disconnect_continue_body": (488, 313),
    "disconnect_confirm_body": (495, 307),
    # 「匹配中／正在寻找房间」弹窗正文；网络卡住时它会一直盖在房间选择页上。
    "room_match_wait": (448, 426),
}

DEFAULT_SETTINGS: dict[str, object] = {
    "entry_method": "normal",
    "room_tier": "free",
    "room_code": "",
    "difficulty": "Expert",
    "count": 1,
    "post_live_action": "exit",
    "member_exit_policy": "reconnect",
    "max_reconnects": 3,
    "debug_recording": False,
    "diagnostic_trace": True,
    "opening_recording": False,
    "adaptive_diagnostics": False,
    "disconnect_jump_enabled": False,
    "song_choice": "unspecified",
}
_SETTINGS = dict(DEFAULT_SETTINGS)
_SETTINGS_LOCK = threading.Lock()

ROOM_TIER_INDEX = {
    "free": 0,
    "beginner": 1,
    "chief": 2,
    "legend": 3,
}
COOPERATIVE_DIFFICULTY_TARGETS = {
    "Easy": (602, 575),
    "Normal": (687, 575),
    "Hard": (769, 575),
    "Expert": (852, 575),
    "Special": (942, 575),
}
MEMBER_DOWNLOAD_TIMEOUT_SECONDS = 60.0
ROOM_SONG_CHOICE_TIMEOUT_SECONDS = 180.0
SONG_CHOICE_TO_READY_TIMEOUT_SECONDS = 60.0
AUTOMATIC_SONG_CHOICE_SECONDS = 20.0
AUTOMATIC_SONG_DECISION_SECONDS = 10.0
AUTOMATIC_PREPARATION_SECONDS = 30.0


class _AutomaticPreparationTransition(Exception):
    """把本局转场观察交回外层，避免继续点击旧页面。"""

    def __init__(self, image, reason):
        self.image = image
        self.reason = reason
POST_SCORE_NAVIGATION_TIMEOUT_SECONDS = 60.0
HOME_LIVE_POINT = (1175, 645)
# 跳车按钮点击点：弹窗1“通信已中断。是否继续演出？”点左侧“中断”；
# 弹窗2“确认中断当前演出返回主页吗？”点右侧粉色“中断”。
DISCONNECT_CONTINUE_INTERRUPT_POINT = (508, 447)
DISCONNECT_CONFIRM_INTERRUPT_POINT = (754, 439)
READY_DELIVERY_OBSERVE_SECONDS = 2.0
# 选曲页坐标沿用贡献者的 1280×720 标定；默认仍选择不指定歌曲。
COOPERATIVE_SONG_RANDOM_POINT = (782, 565)
COOPERATIVE_SONG_UNSPECIFIED_POINT = (780, 647)
COOPERATIVE_SONG_CONFIRM_POINT = (1068, 647)
COOPERATIVE_SONG_CHOICES = ("unspecified", "random", "current", "manual")
COOPERATIVE_SONG_CHOICE_PAUSE_SECONDS = 10.0
ROOM_RECOVERY_TRIAL_ENV = "MAABANGDREAM_COOPERATIVE_ROOM_RECOVERY_TRIAL"
ROOM_CONFIRM_POINT = (1060, 650)
ROOM_PREPARATION_RETRY_LIMIT = 2
# 「匹配中」转圈弹窗：正常匹配会自行消失，网络卡住时它会一直不关，
# 房间选择页被盖住但页面标记仍在，旧逻辑只能等到超时失败。
# 连续可见超过阈值才判定卡死，避免误伤正常匹配。
ROOM_MATCH_STALL_SECONDS = 12.0
ROOM_MATCH_RECOVERY_LIMIT = 2
ROOM_MATCH_POPUP_THRESHOLD = 0.90
# 弹窗底部居中「取消」按钮（1280×720 标定，取自 2026-10-12 截图）。
ROOM_MATCH_CANCEL_POINT = (637, 525)


def _frame_is_black_transition(image: np.ndarray) -> bool:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(gray.mean()) < 6.0 and float(gray.std()) < 6.0


class CooperativePlayfieldEntryEvidence:
    """为准备后漏黑场保留的有界演奏场动态证据。

    PlayfieldDetector 的生命条和白色判定线在准备页也可能同时出现，不能单独
    放行。这里仅观察判定线上方的音符区域：要求连续两帧出现局部列变化，并
    拒绝覆盖大面积列的转场/变暗。它只决定成员退出监听何时结束，不参与
    Native 首音锚点、scheduler 或任何歌曲时间计算。
    """

    _REFERENCE_HEIGHT = 720
    _TOP = 430
    _BOTTOM = 570
    _COLUMN_CHANGE_THRESHOLD = 18.0
    _MIN_CHANGED_COLUMNS = 12
    _BROAD_FRACTION = 0.30
    _REQUIRED_NARROW_EVENTS = 2

    def __init__(self) -> None:
        self._previous_columns: np.ndarray | None = None
        self._narrow_motion_streak = 0

    def reset(self) -> None:
        self._previous_columns = None
        self._narrow_motion_streak = 0

    def observe(self, image: np.ndarray, *, playfield_visible: bool) -> bool:
        if not playfield_visible:
            self.reset()
            return False
        if (
            not isinstance(image, np.ndarray)
            or image.ndim != 3
            or image.shape[2] < 3
            or image.shape[0] < 2
            or image.shape[1] < 2
        ):
            self.reset()
            return False
        height = image.shape[0]
        scale = height / self._REFERENCE_HEIGHT
        top = max(0, min(height - 1, round(self._TOP * scale)))
        bottom = max(top + 1, min(height, round(self._BOTTOM * scale)))
        columns = image[top:bottom, :, :3].astype("float32").mean(axis=(0, 2))
        if self._previous_columns is None:
            self._previous_columns = columns
            return False
        changed_columns = int(np.count_nonzero(
            np.abs(columns - self._previous_columns)
            >= self._COLUMN_CHANGE_THRESHOLD
        ))
        self._previous_columns = columns
        if changed_columns >= image.shape[1] * self._BROAD_FRACTION:
            # 整屏淡入、成员等待弹窗及其遮罩都会造成大面积同向变化，不是音符。
            self._narrow_motion_streak = 0
            return False
        if changed_columns < self._MIN_CHANGED_COLUMNS:
            self._narrow_motion_streak = 0
            return False
        self._narrow_motion_streak += 1
        return self._narrow_motion_streak >= self._REQUIRED_NARROW_EVENTS


def cooperative_play_params(
    settings: dict[str, object],
    *,
    effective_difficulty: str | None = None,
) -> dict[str, object]:
    return {
        "difficulty": str(effective_difficulty or settings["difficulty"]),
        "require_profile": True,
        "settings_gate_required": True,
        "debug_recording": bool(settings["debug_recording"]),
        "diagnostic_trace": bool(settings["diagnostic_trace"]),
        "opening_recording": bool(settings.get("opening_recording",False)),
        "adaptive_diagnostics": bool(settings.get("adaptive_diagnostics", False)),
        "duration_seconds": 600,
        "startup_timeout_seconds": 60,
        "dpi": 240,
        "game_fps": 60,
        "render_quality": "standard",
        "wait_for_completion": True,
        "completion_missing_frames": 30,
        "require_completion": True,
        "save_result_frame": True,
        "result_back_attempts": 30,
        "result_back_interval_seconds": 1.5,
        "continue_after_life_depleted": True,
        "run_mode": "cooperative",
        "confirm_final_cover": True,
        "cooperative_member_loading_guard_enabled": settings.get(
            "cooperative_member_loading_guard_enabled", True
        ),
        "final_cover_timeout_seconds": MEMBER_DOWNLOAD_TIMEOUT_SECONDS,
        "native_prearm_deferred": True,
        "life_depleted_jump_request": bool(
            settings.get("disconnect_jump_enabled", False)
        ),
    }


class MemberExited(RuntimeError):
    pass


class JumpOutUnavailable(RuntimeError):
    """协力局已安全跳车或无法继续自动恢复，应立即结束任务。"""


class RoomPreparationTimeout(RoomEntryTransient):
    """准备页未在观察预算内送达，可执行有界主页恢复。"""


def configure_cooperative_settings(params: dict[str, object]) -> dict[str, object]:
    with _SETTINGS_LOCK:
        candidate = (
            dict(DEFAULT_SETTINGS)
            if bool(params.get("reset", False))
            else dict(_SETTINGS)
        )
        for key in DEFAULT_SETTINGS:
            if key in params:
                candidate[key] = params[key]
        count = int(candidate.get("count", 1))
        if not 0 <= count <= 999:
            raise ValueError("协力演出次数必须是0到999的整数，0表示无限")
        candidate["count"] = count
        song_choice = str(candidate.get("song_choice", "unspecified"))
        if song_choice not in COOPERATIVE_SONG_CHOICES:
            raise ValueError("协力歌曲选择必须是 unspecified/random/current/manual 之一")
        candidate["song_choice"] = song_choice
        _SETTINGS.clear()
        _SETTINGS.update(candidate)
        return dict(_SETTINGS)


def current_cooperative_settings() -> dict[str, object]:
    with _SETTINGS_LOCK:
        return dict(_SETTINGS)


def cooperative_profile_preflight(context: Context, difficulty: str) -> str | None:
    """任务一开始就校验 Profile 与环境签名，失败返回可读原因。

    原实现把 Profile 解析放在准备页的流速门禁里，自动化已经完成整段导航
    才可能被拒。这里提前用截图分辨率、固定 DPI/帧率/画质和引擎构造签名；
    旧 Profile 中的视觉设置字段只兼容读取，不参与匹配。
    """
    store = RealtimeProfileStore(PROJECT_ROOT / "profiles")
    try:
        image = context.tasker.controller.post_screencap().wait().get()
    except Exception:
        # 控制器尚未就绪时无法构造签名，交给准备页门禁处理。
        return None
    options = store.runtime_options()
    signature = EnvironmentSignature(
        frame_resolution(image),
        COOPERATIVE_DPI,
        COOPERATIVE_GAME_FPS,
        COOPERATIVE_RENDER_QUALITY,
        1.0,
        engine=engine_from_native_flag(
            options.get("native_realtime_enabled", False)
        ),
    )
    try:
        store.resolve_latest_for_environment(
            difficulty=difficulty,
            current_signature=signature,
        )
    except ValueError as exc:
        return f"开局前 Profile 环境校验失败：{exc}"
    return None


def should_stay_in_room(settings: dict[str, object]) -> bool:
    """私有房间的房主或成员可在演出后继续复用当前房间。"""
    return (
        str(settings.get("entry_method", "normal")) in {"friend", "private", "host_invite_all"}
        and str(settings.get("post_live_action", "exit")) == "stay"
    )


def classify_room_tier(image: np.ndarray) -> str | None:
    """Classify the selected centre room card by its stable saturated colour."""
    if (
        not isinstance(image, np.ndarray)
        or image.shape[0] < 487
        or image.shape[1] < 753
    ):
        return None
    card = image[194:487, 525:753]
    hsv = cv2.cvtColor(card, cv2.COLOR_BGR2HSV)
    mask = (hsv[:, :, 1] >= 90) & (hsv[:, :, 2] >= 80)
    hues = hsv[:, :, 0][mask]
    if hues.size < 300:
        return None
    histogram = np.bincount(hues, minlength=180)
    hue = int(np.argmax(histogram))
    if 84 <= hue <= 96:
        return "free"
    if 165 <= hue <= 179:
        return "beginner"
    if 97 <= hue <= 112:
        return "chief"
    if 10 <= hue <= 28:
        return "legend"
    return None


def cooperative_task_id(argv) -> str | None:
    """仅使用 MaaFramework 回调提供的稳定任务 ID。"""
    value = getattr(getattr(argv, "task_detail", None), "task_id", None)
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip()
    return text if text and text != "0" else None


class CooperativeLiveFlow:
    def __init__(
        self,
        context: Context,
        settings: dict[str, object],
        *,
        progress_callback: Callable[[int, int], None] | None = None,
        stamina_argv=None,
        task_id: str | None = None,
    ) -> None:
        self.context = context
        self.stamina_argv = stamina_argv
        self.settings = dict(settings)
        self.task_id = task_id
        self.friend_machine: CooperativeFriendFlow | None = None
        # 本次进程候选只在任务入口读取，避免导航中途改变重试语义。
        self.room_recovery_trial = os.environ.get(ROOM_RECOVERY_TRIAL_ENV) == "1"
        print(f"CooperativeLive room_recovery_trial={self.room_recovery_trial}", flush=True)
        # 在导航输入前冻结本任务的保护开关，两条封面门禁共享，不逐帧读文件。
        if "cooperative_member_loading_guard_enabled" not in self.settings:
            self.settings["cooperative_member_loading_guard_enabled"] = RealtimeProfileStore(
                PROJECT_ROOT / "profiles"
            ).runtime_options()["cooperative_member_loading_guard_enabled"]
        if not isinstance(self.settings["cooperative_member_loading_guard_enabled"], bool):
            raise ValueError("cooperative_member_loading_guard_enabled 必须是布尔值")
        print(
            "CooperativeLive cooperative_member_loading_guard_enabled="
            f"{self.settings['cooperative_member_loading_guard_enabled']} source=task_snapshot",
            flush=True,
        )
        self.effective_difficulty = str(settings["difficulty"])
        self.progress_callback = progress_callback
        self.detector = LifeDetector()
        # 准备完毕后的短黑场可能只持续一帧；漏检时先用与本局身份一致的
        # 稳定最终封面放行；演奏场误判不能抢先结束最终封面的连续检测。
        self.playfield_entry_evidence = CooperativePlayfieldEntryEvidence()
        self.song_choice_pause_pending = True
        self.templates = {
            path.stem: imread_unicode(path, cv2.IMREAD_COLOR)
            for path in TEMPLATE_DIR.glob("*.png")
        }
        missing = [name for name, image in self.templates.items() if image is None]
        if missing:
            raise RuntimeError(f"协力模板损坏：{', '.join(missing)}")

    def stopped(self) -> bool:
        return bool(self.context.tasker.stopping)

    @property
    def controller(self):
        """Always return MaaFramework's current reverse-controller proxy.

        Nested pipeline tasks may replace the proxy, so retaining the value
        seen in ``__init__`` can dereference an already released native handle.
        """
        return self.context.tasker.controller

    def capture(self) -> np.ndarray:
        if self.stopped():
            raise InterruptedError("用户已停止任务")
        try:
            started_at = time.monotonic()
            if getattr(self, "_post_score_refresh", False):
                image = capture_image(self.context, node="ResultRefreshScreen")
            else:
                image = capture_image(self.context)
            self._last_capture_timestamp = time.monotonic()
            self._last_capture_duration_ms = (self._last_capture_timestamp - started_at) * 1000
            evidence = getattr(self, "_room_entry_evidence", None)
            if evidence is not None:
                try:
                    evidence.observe(image, self._last_capture_timestamp, self.templates)
                except Exception as exc:
                    print(f"RoomEntry diagnostics_warning={type(exc).__name__}: {exc}", flush=True)
            return image
        except ScreenRefreshCancelled as exc:
            raise InterruptedError("用户已停止任务") from exc

    def _startup_record(self, image, phase, **details):
        if self.settings.get("opening_recording", False):
            try:
                from .live_session import retain_opening_observation
                retain_opening_observation(image, getattr(self, "_last_capture_timestamp", None), phase,
                    {"source": "existing-room-capture", "timestamp_kind": "capture-completed-upper-bound", **details})
            except Exception as exc:
                print(f"Opening diagnostics_warning={type(exc).__name__}: {exc}", flush=True)
        recorder = getattr(self, "_startup_recorder", None)
        if recorder is not None:
            try:
                recorder.record(image, time.monotonic(), {
                    "phase": phase,
                    "capture_ms": getattr(self, "_last_capture_duration_ms", None),
                    "captured_at": getattr(self, "_last_capture_timestamp", None),
                    **details,
                })
            except Exception as exc:
                print(f"CooperativeStartup diagnostics_warning={type(exc).__name__}: {exc}", flush=True)

    def _start_startup_diagnostics(self):
        if not self.settings.get("diagnostic_trace", False) or getattr(self, "_startup_recorder", None) is not None:
            return
        try:
            run = current_live_run()
            self._startup_recorder = CooperativeStartupRecorder(
                PROJECT_ROOT / "debug" / "recordings", getattr(run, "run_id", None),
                loading_guard_enabled=self.settings["cooperative_member_loading_guard_enabled"],
                retain_on_failure=bool(self.settings.get("adaptive_diagnostics", False)) or not (
                    self.settings.get("debug_recording", False) or self.settings.get("opening_recording", False)
                ),
            )
            print(f"CooperativeStartup recording={self._startup_recorder.output_dir}", flush=True)
        except Exception as exc:
            print(f"CooperativeStartup diagnostics_warning={type(exc).__name__}: {exc}", flush=True)

    def template_box(
        self,
        image: np.ndarray,
        name: str,
        threshold: float = 0.90,
    ) -> tuple[int, int, int, int] | None:
        template = self.templates[name]
        x, y = TEMPLATE_POSITIONS[name]
        padding = 8
        left = max(0, x - padding)
        top = max(0, y - padding)
        right = min(image.shape[1], x + template.shape[1] + padding)
        bottom = min(image.shape[0], y + template.shape[0] + padding)
        search = image[top:bottom, left:right]
        if search.shape[0] < template.shape[0] or search.shape[1] < template.shape[1]:
            return None
        _, score, _, location = cv2.minMaxLoc(
            cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
        )
        if float(score) < threshold:
            return None
        return (
            left + int(location[0]),
            top + int(location[1]),
            int(template.shape[1]),
            int(template.shape[0]),
        )

    def visible(self, image: np.ndarray, name: str, threshold: float = 0.90) -> bool:
        return self.template_box(image, name, threshold) is not None

    def pipeline_box(self, image: np.ndarray, node: str):
        if self.stopped():
            raise InterruptedError("用户已停止任务")
        result = self.context.run_recognition(node, image)
        if not result or not result.hit:
            return None
        return result.box

    def click(self, point: tuple[int, int]) -> None:
        _maa_click(self.context, point)

    def guarded_song_choice_click(self, point: tuple[int, int]) -> bool:
        return guarded_song_choice_click(
            self, point, "cooperative", TEMPLATE_POSITIONS["song_unspecified"],
        )

    def wait_for(
        self,
        names: tuple[str, ...],
        *,
        timeout: float,
        interval: float = 0.35,
        detect_member_exit: bool = True,
    ) -> tuple[str | None, np.ndarray]:
        deadline = time.monotonic() + timeout
        image = self.capture()
        while True:
            room_wait_visible = False
            if detect_member_exit:
                check_preplay_connection_failed(self, image)
            if detect_member_exit and self.visible(
                image,
                "member_exit_title",
                0.93,
            ):
                raise MemberExited("协力成员退出房间")
            for name in names:
                if name == "playfield":
                    if self.detector.detect(image).visible:
                        return name, image
                elif self.visible(image, name):
                    if getattr(self, "_observing_preparation_countdown", False):
                        self._observe_preparation_countdown(name, image)
                    return name, image
            if getattr(self, "_observing_preparation_countdown", False):
                if "ready_button" in names and self._preparation_page_difficulty(image) is not None:
                    self._observe_preparation_countdown("preparation-page", image)
                    return "preparation-page", image
                room_wait_visible = self.visible(image, "room_wait")
            if getattr(self, "_observing_preparation_countdown", False):
                self._observe_preparation_countdown("room-wait" if room_wait_visible else None, image)
            if time.monotonic() >= deadline:
                return None, image
            time.sleep(interval)
            image = self.capture()

    def dismiss_member_exit(self) -> None:
        image = self.capture()
        check_preplay_connection_failed(self, image)
        if self.visible(image, "member_exit_title", 0.93):
            # 当前版本弹窗：标题“错误”，正文“由于XX退出房间。将返回
            # 房间选择界面。”，底部居中“确定”按钮。
            self.click((638, 525))
            if self.stopped():
                raise InterruptedError("用户已停止任务")
            time.sleep(0.8)

    def dismiss_connect_failed(self, attempts: int = 5) -> bool:
        return retry_connection_failed(self, attempts)

    def _adb_shell(self, args) -> tuple[int, str]:
        """把 MaaFramework 控制器 shell 通道适配成 (returncode, output)。"""
        command = " ".join(str(part) for part in args)
        try:
            output = self.controller.post_shell(command, 8000).wait().get()
            return 0, str(output or "")
        except Exception as exc:  # noqa: BLE001 - 任何失败都要 fail-closed
            return -1, str(exc)

    def _wait_and_click(
        self,
        name: str,
        point: tuple[int, int],
        timeout: float,
    ) -> bool:
        """有界等待模板出现并点击一次；超时或停止时失败。"""
        deadline = time.monotonic() + float(timeout)
        while time.monotonic() < deadline:
            if self.stopped():
                raise InterruptedError("用户已停止任务")
            image = self.capture()
            if self.visible(image, name, 0.93):
                self.click(point)
                return True
            time.sleep(0.35)
        return False

    def disconnect_jump_out(self, *, popup_timeout_s: float = 25.0) -> bool:
        """历史按游戏 UID 隔离网络的跳车实现；当前联机流程不调用。

        真实弹窗顺序（2026-09-07 雷电录像）：按游戏 UID 屏蔽出口流量 → 游戏
        退后台再切回 → 弹窗1“通信已中断。是否继续演出？”点左侧“中断” →
        弹窗2“确认中断当前演出返回主页吗？”点右侧“中断” → 恢复网络 →
        “连接失败。”弹窗有界点“重试”直到回主页。任何一步失败都在 finally
        恢复网络（fail-closed），绝不把模拟器留在网络隔离状态。
        """
        gate = UidBlackholeGate(self._adb_shell)
        try:
            required = {
                "disconnect_continue_body",
                "disconnect_confirm_body",
            }
            if not required.issubset(self.templates):
                # 模板未提取时不做任何网络/前台扰动，直接 fail-closed。
                print(
                    "CooperativeDisconnectJump popup_template_missing=true",
                    flush=True,
                )
                return False
            # MuMu 12 的内核没有 iptables owner 模块，uidrange 是唯一可用
            # 的后端；老环境写入失败时回退到 iptables owner。
            gate.cleanup_stale()
            if gate.block():
                print(
                    "CooperativeDisconnectJump gate_backend=uidrange",
                    flush=True,
                )
            else:
                gate.restore()
                gate = GameNetworkGate(self._adb_shell)
                if not gate.block():
                    print(
                        "CooperativeDisconnectJump gate_block_failed=true "
                        f"reason={gate.last_error or 'unknown'}",
                        flush=True,
                    )
                    return False
                print(
                    "CooperativeDisconnectJump gate_backend=iptables-owner",
                    flush=True,
                )
            # 退后台再切回；网络隔离状态下切回会触发“是否切换到单人演奏”弹窗。
            self.controller.post_click_key(3).wait()
            time.sleep(0.6)
            self.controller.post_start_app(GAME_PACKAGE).wait()
            if not self._wait_and_click(
                "disconnect_continue_body",
                DISCONNECT_CONTINUE_INTERRUPT_POINT,
                popup_timeout_s,
            ):
                print(
                    "CooperativeDisconnectJump continue_popup_missed=true",
                    flush=True,
                )
                return False
            if not self._wait_and_click(
                "disconnect_confirm_body",
                DISCONNECT_CONFIRM_INTERRUPT_POINT,
                10.0,
            ):
                print(
                    "CooperativeDisconnectJump confirm_popup_missed=true",
                    flush=True,
                )
                return False
            # 先恢复网络，再对“连接失败。”做有界重试；网络隔离状态下点重试
            # 无效是游戏正常表现。
            if not gate.restore():
                print(
                    "CooperativeDisconnectJump network_restore_failed=true",
                    flush=True,
                )
                return False
            time.sleep(0.8)
            self.dismiss_connect_failed()
            print("CooperativeDisconnectJump completed=true", flush=True)
            return True
        finally:
            gate.restore()

    def ensure_room_page(self, timeout: float = 15.0) -> np.ndarray:
        state, image = self.wait_for(("room_search",), timeout=timeout)
        if state is None:
            raise RuntimeError("未识别协力房间选择页")
        return image

    def close_sss_guide(self) -> None:
        # 调用前 select_normal_room 已确认传说卡居中选中；一次性 SSS
        # 引导若存在会立即出现。没有引导关闭按钮说明本账号早已关过，
        # 直接返回，不再按固定 8 帧空等（实测每局浪费约 8 秒）。
        for attempt in range(8):
            image = self.capture()
            if self.visible(image, "sss_guide_close"):
                self.click((980, 648))
                time.sleep(0.7)
                return
            if classify_room_tier(image) == "legend":
                return
            time.sleep(0.2)

    def select_normal_room(self) -> None:
        started = time.monotonic()
        image = self.ensure_room_page()
        target = str(self.settings["room_tier"])
        if target not in ROOM_TIER_INDEX:
            raise ValueError(f"不支持的协力房间档位：{target}")
        actual = classify_room_tier(image)
        print(
            "CooperativeLive select_room reached_selection "
            f"target={target} actual={actual or 'unknown'} "
            f"elapsed={time.monotonic() - started:.2f}s",
            flush=True,
        )

        # Never reset the carousel to Free before selecting another room.
        # Free and Legend are the two endpoints, so swipe straight toward that
        # endpoint.  If the game snaps only one card per gesture, repeat in the
        # same direction and re-read the centre card; never traverse the wrong
        # way first.  Middle tiers use the current classified index directly.
        swipes = 0
        for _ in range(4):
            if actual == target:
                break
            if target == "free":
                start, end, duration = (250, 360), (1050, 360), 500
            elif target == "legend":
                start, end, duration = (1050, 360), (250, 360), 500
            elif actual in ROOM_TIER_INDEX:
                moving_right = (
                    ROOM_TIER_INDEX[target] > ROOM_TIER_INDEX[actual]
                )
                start, end, duration = (
                    ((820, 360), (455, 360), 280)
                    if moving_right
                    else ((455, 360), (820, 360), 280)
                )
            else:
                # Unknown centre card: move toward the nearest known endpoint
                # once, then let the next classified frame choose direction.
                if ROOM_TIER_INDEX[target] <= 1:
                    start, end, duration = (250, 360), (1050, 360), 500
                else:
                    start, end, duration = (1050, 360), (250, 360), 500
            _maa_swipe(self.context, start, end, duration)
            swipes += 1
            time.sleep(0.45)
            image = self.capture()
            actual = classify_room_tier(image)

        if actual != target:
            raise RuntimeError(
                f"协力房间档位复核失败：期望 {target}，识别为 {actual or 'unknown'}"
            )
        if target == "legend":
            self.close_sss_guide()
        print(
            "CooperativeLive select_room ready_to_click "
            f"target={target} swipes={swipes} "
            f"elapsed={time.monotonic() - started:.2f}s",
            flush=True,
        )
        self.click(ROOM_CONFIRM_POINT)
        failure_reason = "点击所选协力房间后仍停留在房间选择页，未开始匹配"
        self.verify_room_entry(failure_reason, confirm_point=ROOM_CONFIRM_POINT)
        print(
            "CooperativeLive select_room room_entry_confirmed "
            f"elapsed={time.monotonic() - started:.2f}s",
            flush=True,
        )

    def verify_room_entry(
        self, failure_reason: str, *, confirm_point: tuple[int, int] | None = None,
    ) -> None:
        trial = getattr(self, "room_recovery_trial", False)
        started = time.monotonic()
        deadline = started + (45.0 if trial else 30.0)
        next_reclick_at = started + 12.0
        reclicks = 0
        departed_frames = 0
        match_popup_since: float | None = None
        match_recoveries = 0
        # 见过匹配弹窗后必须拿到可信房间标记，未知页不能再走三帧离页捷径。
        match_seen = False
        while time.monotonic() < deadline:
            if self.stopped():
                raise InterruptedError("用户已停止任务")
            image = self.capture()
            check_preplay_connection_failed(self, image)
            if self.visible(image, "member_exit_title", 0.93):
                raise MemberExited("协力成员退出房间")
            if any(
                self.visible(image, name)
                for name in ("room_wait", "song_unspecified", "ready_button")
            ):
                self._room_observation_confirmed = True
                print(
                    "CooperativeLive room_entry=confirmed marker=known-lobby",
                    flush=True,
                )
                return
            # 「匹配中」弹窗盖住选择页时页面标记可能仍然可见，但游戏已经
            # 不再响应点击。必须单独判定：连续可见超过阈值就取消重进，
            # 不能把它当成「仍停留在选择页」继续等。
            if self.visible(
                image, "room_match_wait", ROOM_MATCH_POPUP_THRESHOLD
            ):
                match_seen = True
                departed_frames = 0
                now = time.monotonic()
                if match_popup_since is None:
                    match_popup_since = now
                elif (
                    match_recoveries < ROOM_MATCH_RECOVERY_LIMIT
                    and now - match_popup_since >= ROOM_MATCH_STALL_SECONDS
                ):
                    match_recoveries += 1
                    print(
                        "CooperativeLive room_entry=match-stall "
                        f"recovery={match_recoveries}/{ROOM_MATCH_RECOVERY_LIMIT} "
                        f"stalled={now - match_popup_since:.1f}s",
                        flush=True,
                    )
                    outcome = self.recover_room_match_stall(confirm_point, deadline=deadline)
                    print("CooperativeLive room_entry=match-stall "
                          f"outcome={outcome} recovery={match_recoveries}", flush=True)
                    if outcome == "entered":
                        return
                    match_popup_since = None
                    departed_frames = 0
                time.sleep(min(0.25, max(0.0, deadline - time.monotonic())))
                continue
            match_popup_since = None
            if self.visible(image, "room_search"):
                departed_frames = 0
                # 仅普通房间仍有选择页证据时重按，加载页不能复用该坐标。
                if not match_seen and trial and confirm_point is not None and reclicks < 2 and time.monotonic() >= next_reclick_at:
                    reclicks += 1
                    next_reclick_at = time.monotonic() + 12.0
                    print(f"CooperativeLive room_entry=reclick attempt={reclicks}/2", flush=True)
                    self.click(confirm_point)
            else:
                departed_frames += 1
                if not match_seen and departed_frames >= 3:
                    # Matchmaking/loading/member collection layouts are
                    # transient and account/network dependent.  Stable
                    # departure from the selection page is sufficient here;
                    # wait_for_preparation owns the longer progression check.
                    print(
                        "CooperativeLive room_entry=confirmed "
                        "marker=left-room-selection",
                        flush=True,
                    )
                    return
            time.sleep(0.25)
        if self.stopped():
            raise InterruptedError("用户已停止任务")
        raise RoomEntryTransient(failure_reason)

    def recover_room_match_stall(
        self, confirm_point: tuple[int, int] | None, *, deadline: float | None = None,
    ) -> str:
        """只按本次新画面恢复匹配，未知页面被动等待，不复用旧页面坐标。"""
        started = time.monotonic()
        deadline = min(deadline if deadline is not None else started + 9.0, started + 9.0)
        cancel_deadline = started + 6.0
        cancelled = False
        backed = False

        def check_stop() -> None:
            if self.stopped():
                raise InterruptedError("用户已停止任务")

        def guard_input() -> None:
            check_stop()
            require_game_foreground(self.controller)
            # 前台核验可能耗时或替换控制器，返回后必须重新检查停止。
            check_stop()

        def observe() -> str:
            check_stop()
            image = self.capture()
            check_preplay_connection_failed(self, image)
            if self.visible(image, "member_exit_title", 0.93):
                raise MemberExited("协力成员退出房间")
            if any(self.visible(image, name) for name in
                   ("room_wait", "song_unspecified", "ready_button")):
                return "entered"
            if self.visible(image, "room_match_wait", ROOM_MATCH_POPUP_THRESHOLD):
                return "popup"
            valid_point = (
                isinstance(confirm_point, tuple) and len(confirm_point) == 2
                and all(isinstance(value, int) and not isinstance(value, bool)
                        for value in confirm_point)
                and 0 <= confirm_point[0] < 1280 and 0 <= confirm_point[1] < 720
            )
            if (valid_point and self.visible(image, "room_search")
                    and self.settings.get("room_tier") in ROOM_TIER_INDEX
                    and classify_room_tier(image) == self.settings.get("room_tier")):
                return "selection"
            return "pending"

        while True:
            check_stop()
            if time.monotonic() >= deadline:
                return "pending"
            state = observe()
            if state == "entered":
                return state
            action = None
            if state == "popup" and not cancelled:
                action = "cancel"
            elif state == "popup" and not backed and time.monotonic() >= cancel_deadline:
                action = "back"
            elif state == "selection":
                action = "reconfirm"
            if action is not None:
                guard_input()
                # 保护期间可能已匹配成功或切页；输入仅消费保护后的新画面。
                latest = observe()
                check_stop()
                if latest == "entered":
                    return latest
                if time.monotonic() >= deadline:
                    return "pending"
                if latest != state:
                    continue
                if action == "back":
                    self.android_back()
                    backed = True
                else:
                    # 通用 click 会再次做耗时前台核验；这里直接消费刚复核的页面，
                    # 避免第二次保护期间停止或入房后仍派发旧坐标。
                    point = ROOM_MATCH_CANCEL_POINT if action == "cancel" else confirm_point
                    detail = self.context.run_task(
                        "RealtimeSettingsClick",
                        {"RealtimeSettingsClick": {"target": [point[0], point[1], 1, 1]}},
                    )
                    check_stop()
                    if not detail or not detail.status.succeeded:
                        raise RuntimeError("匹配恢复点击作业失败")
                    cancelled = True
                    if action == "cancel":
                        cancel_deadline = time.monotonic() + 6.0
                guard_input()
                print(
                    "CooperativeLive room_entry=match-stall "
                    f"action={action} page={latest}",
                    flush=True,
                )
                if action == "reconfirm":
                    return "reconfirmed"
                continue
            time.sleep(min(0.25, max(0.0, deadline - time.monotonic())))

    def android_back(self) -> None:
        """调用方已复核前台和页面；此处重取代理并验证本次作业回执。"""
        if self.stopped():
            raise InterruptedError("用户已停止任务")
        job = self.controller.post_click_key(4)
        job.wait()
        if self.stopped():
            raise InterruptedError("用户已停止任务")
        if not job.succeeded:
            raise RuntimeError("匹配恢复 Android BACK 作业失败")

    def open_room_search(self) -> None:
        self.ensure_room_page()
        self.click((665, 650))
        state, _ = self.wait_for(
            ("search_private", "search_friend"), timeout=8.0
        )
        if state is None:
            raise RuntimeError("点击房间搜索后未出现搜索方式弹窗")

    def new_friend_machine(self, role: str) -> CooperativeFriendFlow:
        task_id = getattr(self, "task_id", None)
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("好友房间操作缺少有效 MaaFramework 任务 ID")
        return CooperativeFriendFlow(
            CooperativeFriendUIAdapter(self, role=role), task_id=task_id
        )

    def enter_friend_room(self) -> None:
        self.friend_machine = self.new_friend_machine("guest")
        self.friend_machine.join_friend_invitation(timeout_s=90.0)
        self._room_observation_confirmed = True

    def enter_host_room(self) -> None:
        self.friend_machine = self.new_friend_machine("host")
        self.friend_machine.host_invite_all(timeout_s=90.0, expected_members=2)
        self._room_observation_confirmed = True
        self.start_host_room()

    def start_host_room(self) -> None:
        machine = getattr(self, "friend_machine", None)
        if machine is None:
            raise RuntimeError("缺少本任务已确认的房主房间，不能复用")
        machine.start_host_room(timeout_s=30.0, expected_members=2)

    def enter_private_room(self) -> None:
        code = str(self.settings.get("room_code", "")).strip()
        if len(code) != 6 or not code.isdecimal():
            raise ValueError("房间号必须是6位数字")
        self.open_room_search()
        self.click((635, 528))
        state, _ = self.wait_for(("private_room_title",), timeout=8.0)
        if state is None:
            raise RuntimeError("未打开私人房间号输入框")
        self.click((640, 370))
        require_game_foreground(self.controller)
        self.controller.post_input_text(code).wait()
        time.sleep(0.4)
        self.click((767, 474))
        self.verify_room_entry("私人房间号无效、房间已关闭或未能进入房间")

    def enter_room(self) -> None:
        method = str(self.settings["entry_method"])
        if method == "normal":
            self.select_normal_room()
        elif method == "friend":
            self.enter_friend_room()
        elif method == "host_invite_all":
            self.enter_host_room()
        elif method == "private":
            self.enter_private_room()
        else:
            raise ValueError(f"不支持的协力入房方式：{method}")

    def pause_for_song_filter(self) -> str | None:
        """留出筛歌窗口，同时观察停止、成员退出和玩家提前确认。"""
        deadline = time.monotonic() + COOPERATIVE_SONG_CHOICE_PAUSE_SECONDS
        while True:
            if self.stopped():
                raise InterruptedError("用户已停止任务")
            state, _ = self.wait_for(
                ("song_unspecified", "ready_button"), timeout=0.0,
            )
            if state == "ready_button":
                return state
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                # 后续输入只消费最新画面；选曲页消失时由外层继续观察。
                return state
            time.sleep(min(0.1, remaining))

    def _observe_preparation_countdown(self, state, image) -> None:
        if self.stopped():
            raise InterruptedError("用户已停止任务")
        now = time.monotonic()
        if state == "song_unspecified" and getattr(self, "_song_choice_observed_at", None) is None:
            self._song_choice_observed_at = now
            self._automatic_preparation_deadline = now + (
                AUTOMATIC_SONG_CHOICE_SECONDS + AUTOMATIC_SONG_DECISION_SECONDS
                + AUTOMATIC_PREPARATION_SECONDS
            )
            print("CooperativeLive countdown stage=song-choice automatic_ready_seconds=60", flush=True)
        if state in {"ready_button", "preparation-page"} and getattr(self, "_preparation_observed_at", None) is None:
            self._preparation_observed_at = now
            deadline = now + AUTOMATIC_PREPARATION_SECONDS
            previous = getattr(self, "_automatic_preparation_deadline", None)
            self._automatic_preparation_deadline = min(previous, deadline) if previous is not None else deadline
            print("CooperativeLive countdown stage=preparation automatic_ready_seconds=30", flush=True)
        deadline = getattr(self, "_automatic_preparation_deadline", None)
        if state in {"song_unspecified", "ready_button", "preparation-page", "room-wait"}:
            self._room_observation_confirmed = True
            # 可辨房间页中断封面连续性，下一段候选须从新截图重新建立。
            self._preparation_cover_resolver = None
        if deadline is None and not getattr(self, "_room_observation_confirmed", False):
            return
        if state is None and isinstance(image, np.ndarray) and image.shape[:2] == (720, 1280):
            if _frame_is_black_transition(image):
                self._preparation_cover_resolver = None
                raise _AutomaticPreparationTransition(image, "black-transition")
            reason = self._observe_preparation_cover(image)
            if reason is not None:
                raise _AutomaticPreparationTransition(image, reason)
        if deadline is not None and now >= deadline:
            raise _AutomaticPreparationTransition(image, "countdown-expired")

    def _preparation_page_difficulty(self, image) -> str | None:
        """用成员卡布局和四枚以上难度圆钮识别页面，按钮可点击性另行核验。"""
        if not isinstance(image, np.ndarray) or image.shape[:2] != (720, 1280):
            return None
        key = self._preparation_frame_key(image)
        if key == getattr(self, "_preparation_page_frame_key", None):
            return self._preparation_page_actual
        self._preparation_page_frame_key = key
        self._preparation_page_actual = None
        gray = cv2.cvtColor(image[537:615, 560:980], cv2.COLOR_BGR2GRAY)
        circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, 1, 65,
            param1=100, param2=21, minRadius=25, maxRadius=36)
        if circles is None:
            return None
        matched = sum(any(abs(cx + 560 - x) <= 12 and abs(cy + 537 - y) <= 12
                          for cx, cy, _ in circles[0])
                      for x, y in COOPERATIVE_DIFFICULTY_TARGETS.values())
        if matched < 4 or occupied_member_count(image) < 2:
            return None
        self._preparation_page_actual = selected_difficulty(image, COOPERATIVE_DIFFICULTY_TARGETS)
        return self._preparation_page_actual

    def _preparation_frame_key(self, image):
        timestamp = getattr(self, "_last_capture_timestamp", None)
        if timestamp is not None:
            # 截图副本沿用采集凭据时，也不能重复推进封面稳定性。
            return ("capture", timestamp)
        return ("direct", id(image), time.monotonic())

    def _observe_preparation_cover(self, image) -> str | None:
        run = current_live_run()
        if run is None:
            return None
        signature = (run.run_id, run.difficulty, run.song_level, run.song_id,
                     run.prepared_for_play, getattr(self, "_preparation_gates_complete", False))
        if getattr(self, "_preparation_cover_signature", None) != signature:
            self._preparation_cover_resolver = None
            self._preparation_cover_signature = signature
            self._last_cover_frame_key = None
        # 同一缓存截图可经过多个观察入口，连续性只消费一次。直接调用保留时间戳兼容。
        key = self._preparation_frame_key(image)
        if key == getattr(self, "_last_cover_frame_key", None):
            return None
        self._last_cover_frame_key = key
        if (self._preparation_page_difficulty(image) is not None
                or self.visible(image, "song_unspecified") or self.visible(image, "room_wait")):
            self._preparation_cover_resolver = None
            return None
        resolver = getattr(self, "_preparation_cover_resolver", None)
        if resolver is None:
            self._start_startup_diagnostics()
            resolver = self.make_final_cover_entry_resolver()
            self._preparation_cover_resolver = resolver
        if resolver is None:
            return None
        resolution = resolver.observe(image)
        observation_only = not getattr(self, "_preparation_gates_complete", False)
        self._startup_record(image, "preparation-cover", **cover_diagnostic(resolver),
                             observation_only=observation_only,
                             candidate_matched=resolution is not None,
                             confirmed=resolution is not None and not observation_only)
        if resolution is None:
            return None
        if observation_only:
            actual_verified = bool(run.prepared_for_play)
            print(f"CooperativeLive final_cover=candidate actual_difficulty_verified={str(actual_verified).lower()} "
                  "profile_gate=unverified input=blocked reason=preparation-gates-incomplete", flush=True)
            return "final-cover-unverified"
        update_live_run(startup_final_cover_image=image.copy(), startup_final_cover_resolution=resolution)
        return "final-cover"

    def _unverified_cover_failure(self):
        run = current_live_run()
        missing = ("匹配 Profile 与准备门禁" if run is not None and run.prepared_for_play
                   else "本局实际难度与匹配 Profile")
        return FinalCoverStartupFailure(f"最终封面已匹配到候选，但未能确认{missing}；未启动演奏输入")

    def wait_for_preparation(self) -> None:
        self._observing_preparation_countdown = True
        try:
            self._wait_for_preparation_page()
        except _AutomaticPreparationTransition as transition:
            self._automatic_start_transition = transition
            print(f"CooperativeLive automatic_ready observation={transition.reason}", flush=True)
        finally:
            self._observing_preparation_countdown = False

    def _wait_for_preparation_page(self) -> None:
        choice_deadline = (
            time.monotonic() + ROOM_SONG_CHOICE_TIMEOUT_SECONDS
        )
        manual_wait_announced = False
        while time.monotonic() < choice_deadline:
            if self.stopped():
                raise InterruptedError("用户已停止任务")
            state, _ = self.wait_for(
                ("song_unspecified", "ready_button"),
                timeout=min(
                    3.0,
                    max(0.1, choice_deadline - time.monotonic()),
                ),
            )
            if self.stopped():
                raise InterruptedError("用户已停止任务")
            # 真实轮询已处理当前图；这里仅兼容直接返回阶段的调用者，不重复计封面帧。
            self._observe_preparation_countdown(state, None)
            if state in {"ready_button", "preparation-page"}:
                # 首轮已提前确认时不把筛歌窗口顺延到后续轮次。
                self.song_choice_pause_pending = False
                return
            if state == "song_unspecified":
                song_choice = str(
                    getattr(self, "settings", {}).get("song_choice", "unspecified")
                )
                if song_choice == "manual":
                    if not manual_wait_announced:
                        print(
                            "CooperativeLive 等待玩家手动选歌并确认；到达准备页后继续演出",
                            flush=True,
                        )
                        manual_wait_announced = True
                    time.sleep(min(0.1, max(0.0, choice_deadline - time.monotonic())))
                    continue
                if (
                    song_choice != "unspecified"
                    and getattr(self, "song_choice_pause_pending", False)
                ):
                    self.song_choice_pause_pending = False
                    print(
                        "CooperativeLive song_choice_pause "
                        f"seconds={COOPERATIVE_SONG_CHOICE_PAUSE_SECONDS} choice={song_choice}",
                        flush=True,
                    )
                    state = self.pause_for_song_filter()
                    if self.stopped():
                        raise InterruptedError("用户已停止任务")
                    if state == "ready_button":
                        return
                    if state != "song_unspecified":
                        continue
                select_song_and_wait(
                    self, song_choice,
                    random_point=COOPERATIVE_SONG_RANDOM_POINT,
                    unspecified_point=COOPERATIVE_SONG_UNSPECIFIED_POINT,
                    confirm_point=COOPERATIVE_SONG_CONFIRM_POINT,
                    timeout=SONG_CHOICE_TO_READY_TIMEOUT_SECONDS, label="协力",
                )
                print(f"CooperativeLive song_choice={song_choice}", flush=True)
                return
        if self.stopped():
            raise InterruptedError("用户已停止任务")
        if str(getattr(self, "settings", {}).get("song_choice")) == "manual":
            raise RoomPreparationTimeout("等待玩家手动选歌并确认180秒后仍未到达准备页")
        raise RoomPreparationTimeout("进入协力房间后180秒内未出现不指定歌曲或准备页")

    def action_argv(self, params: dict[str, object]):
        return SimpleNamespace(
            custom_action_param=json.dumps(params, ensure_ascii=False),
            task_detail=getattr(getattr(self, "stamina_argv", None), "task_detail", None),
        )

    def _observe_automatic_start(self, transition, failure_reason=None) -> None:
        if self.stopped():
            raise InterruptedError("用户已停止任务")
        self._start_startup_diagnostics()
        run = current_live_run()
        if transition.reason == "final-cover-unverified":
            raise self._unverified_cover_failure()
        if not (transition.reason == "final-cover" and run is not None
                and run.startup_final_cover_resolution is not None):
            self.watch_member_exit_before_black(
                initial_image=transition.image, continue_after_black=True,
            )
        if not getattr(self, "_preparation_gates_complete", False):
            detail = failure_reason or "未能实读本局准备页的实际难度与 Profile"
            raise FinalCoverStartupFailure(f"已转入自动准备后的封面观察，但{detail}；未启动演奏输入")

    def prepare(self) -> None:
        transition = getattr(self, "_automatic_start_transition", None)
        if transition is not None:
            self._observe_automatic_start(transition)
            return
        try:
            self._prepare_from_page()
        except _AutomaticPreparationTransition as transition:
            self._observe_automatic_start(transition)

    def _wait_for_automatic_start(self, initial_image) -> np.ndarray:
        # 页面已自行推进时，只观察当前画面直至转场或本局截止，不重发准备页坐标。
        deadline = getattr(self, "_automatic_preparation_deadline", None)
        if deadline is None:
            deadline = time.monotonic() + ROOM_SONG_CHOICE_TIMEOUT_SECONDS
        image = initial_image
        while True:
            if self.stopped():
                raise InterruptedError("用户已停止任务")
            check_preplay_connection_failed(self, image)
            if self.visible(image, "member_exit_title", 0.93):
                raise MemberExited("协力成员退出房间")
            if self.visible(image, "ready_button"):
                self._observe_preparation_countdown("ready_button", None)
                return image
            if self._preparation_page_difficulty(image) is not None:
                self._observe_preparation_countdown("preparation-page", image)
                return image
            self._observe_preparation_countdown(None, image)
            if time.monotonic() >= deadline:
                raise _AutomaticPreparationTransition(image, "countdown-expired")
            time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))
            image = self.capture()

    def _prepare_from_page(self) -> None:
        image = self._capture_preparation_page()
        difficulty = str(self.settings["difficulty"])
        difficulty_params = {
            "difficulty": difficulty,
            "max_attempts": 3,
            "verify_delay_seconds": 0.25,
            "identity_read_attempts": 2,
            "identity_retry_delay_seconds": 0.15,
            "difficulty_targets": COOPERATIVE_DIFFICULTY_TARGETS,
            "song_level_roi": (130, 580, 56, 38),
            "song_title_roi": (105, 535, 430, 52),
            "song_identity": False,
            "mode": "cooperative",
            "debug_recording": bool(self.settings["debug_recording"]),
        }
        if difficulty == "Special":
            # 协力歌曲由房间决定；Special 不存在时显式回退 Expert，后续流程
            # 必须只消费实际选中的难度，不能继续拿 Special 谱面演奏。
            difficulty_params["fallback_difficulties"] = ["Expert"]
        difficulty_action = RealtimeDifficultySelect()
        selected = difficulty_action.run_for_cooperative(
            self.context, self.action_argv(difficulty_params),
            capture=self._capture_preparation_page,
            can_select=lambda image: self.visible(image, "ready_button"),
            initial_image=image,
            wait_for_button=self._wait_for_ready_button_or_transition,
            transition_errors=(_AutomaticPreparationTransition, FinalCoverStartupFailure,
                               MemberExited, RoomEntryTransient, InterruptedError),
        )
        if not selected:
            if self.stopped():
                raise InterruptedError("用户已停止任务")
            if getattr(self, "_automatic_preparation_deadline", None) is not None:
                image = self.capture()
                if not self.visible(image, "ready_button"):
                    self._wait_for_automatic_start(image)
            raise RuntimeError(f"协力准备页未能选择并复核 {difficulty} 难度")
        run = current_live_run()
        if run is None or not run.prepared_for_play:
            raise RuntimeError("协力难度选择成功但缺少本局实际难度证据")
        effective_difficulty = str(run.difficulty)
        if effective_difficulty != difficulty and not (
            difficulty == "Special" and effective_difficulty == "Expert"
        ):
            raise RuntimeError(
                "协力实际难度不符合回退策略："
                f"请求 {difficulty}，实际 {effective_difficulty}"
            )
        self.effective_difficulty = effective_difficulty

        performance_params = {
            "difficulty": effective_difficulty,
            "require_profile": True,
            "dpi": COOPERATIVE_DPI,
            "game_fps": COOPERATIVE_GAME_FPS,
            "render_quality": COOPERATIVE_RENDER_QUALITY,
            "coordinates": {"gear": (946, 650)},
            "defer_native_prearm": True,
            "cache_preparation_image": True,
        }
        performance_action = RealtimePerformanceSettingsGate()
        verified = performance_action.run_for_cooperative(
            self.context, self.action_argv(performance_params),
            capture=self._capture_preparation_page,
            transition_errors=(_AutomaticPreparationTransition, FinalCoverStartupFailure,
                               MemberExited, RoomEntryTransient, InterruptedError),
        )
        if not verified:
            raise RuntimeError("协力准备页流速复核失败")
        self._preparation_gates_complete = True
        self._preparation_cover_resolver = None
        deadline = getattr(self, "_automatic_preparation_deadline", None)
        if deadline is not None and time.monotonic() >= deadline:
            raise _AutomaticPreparationTransition(None, "countdown-expired")
        run = current_live_run()
        initial_image = None if run is None else run.cooperative_prestart_image
        if initial_image is not None:
            self._last_capture_timestamp = getattr(run, "cooperative_prestart_captured_at", None)
        ready_image = self.ensure_performance_mode_off(
            initial_image=initial_image,
        )
        ready_transition = self.ready_up_and_verify(initial_image=ready_image)
        if ready_transition != "black":
            self.watch_member_exit_before_black()
        print(
            "CooperativeLive ready=true "
            f"requested_difficulty={difficulty} "
            f"effective_difficulty={effective_difficulty} "
            "speed_gate=verified",
            flush=True,
        )

    def _capture_preparation_page(self, initial_image=None):
        image = self.capture() if initial_image is None else initial_image
        if self.stopped():
            raise InterruptedError("用户已停止任务")
        check_preplay_connection_failed(self, image)
        if self.visible(image, "member_exit_title", 0.93):
            raise MemberExited("协力成员退出房间")
        state = "ready_button" if self.visible(image, "ready_button") else None
        if state is None and self._preparation_page_difficulty(image) is not None:
            state = "preparation-page"
        self._observe_preparation_countdown(state, image)
        if state is None:
            # 未辨页面只被动观察，不能给难度和设置动作提供旧坐标依据。
            return self._wait_for_automatic_start(image)
        return image

    def ensure_performance_mode_off(
        self,
        *,
        initial_image: np.ndarray | None = None,
    ) -> np.ndarray | None:
        """协力房间页关闭 3D/MV 演出表现，防止演出场背景变化提前触发谱面。

        房间页左下角与单人准备页同布局：循环箭头切换按钮位于
        ``MODE_TOGGLE_POINT``，其右侧标签显示当前模式。标签区域读不到
        强饱和色即视为 OFF。点击后仍无法确认关闭（例如界面改版或坐标
        漂移）时不阻断本局：保留证据截图并继续，让既有门控推进演出。
        """
        image = initial_image
        for attempt in range(4):
            if self.stopped():
                raise InterruptedError("用户已停止任务")
            reused = image is not None
            if image is None:
                image = self.capture()
            if not self.visible(image, "ready_button"):
                self._observe_preparation_countdown(
                    "preparation-page" if self._preparation_page_difficulty(image) is not None else None, image)
                # 遮挡恢复后仍须完成表现设置，只有当前可点击页面才允许操作。
                image = self._wait_for_ready_button_or_transition(image)
                reused = False
            deadline = getattr(self, "_automatic_preparation_deadline", None)
            if deadline is not None:
                self._observe_preparation_countdown("ready_button" if self.visible(image, "ready_button") else None, image)
                if not self.visible(image, "ready_button"):
                    image = self._wait_for_automatic_start(image)
            if live_performance_mode_is_off(image):
                print(
                    "CooperativeLive performance_mode=off confirmed=true "
                    f"reused_preparation_image={str(reused).lower()}",
                    flush=True,
                )
                return image
            if attempt == 0:
                self._save_performance_mode_evidence(image, "before")
            self.click(MODE_TOGGLE_POINT)
            time.sleep(0.6)
            image = None
        try:
            self._save_performance_mode_evidence(self.capture(), "after")
        except InterruptedError:
            raise
        print(
            "CooperativeLive performance_mode=off confirmed=false "
            "action=continue-with-warning attempts=4",
            flush=True,
        )
        return None

    def _save_performance_mode_evidence(self, image: np.ndarray, stage: str) -> None:
        try:
            evidence_dir = PROJECT_ROOT / "debug"
            evidence_dir.mkdir(parents=True, exist_ok=True)
            path = evidence_dir / (
                "cooperative-performance-mode-"
                f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{stage}.png"
            )
            imwrite_unicode(path, image)
            print(f"CooperativeLive performance_mode_evidence={path}", flush=True)
        except Exception as exc:  # noqa: BLE001 - 证据失败不阻断演出流程
            print(
                "CooperativeLive performance_mode_evidence_failed="
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )

    def ready_up_and_verify(
        self,
        *,
        initial_image: np.ndarray | None = None,
    ) -> str:
        """点击“准备完毕”并确认按钮消失，防止触控未送达造成空演奏。"""
        if self.stopped():
            raise InterruptedError("用户已停止任务")
        self._start_startup_diagnostics()
        image = initial_image
        for attempt in range(3):
            if self.stopped():
                raise InterruptedError("用户已停止任务")
            reused = image is not None
            if image is None:
                image = self.capture()
            if self.stopped():
                raise InterruptedError("用户已停止任务")
            check_preplay_connection_failed(self, image)
            if self.visible(image, "member_exit_title", 0.93):
                raise MemberExited("协力成员退出房间")
            box = self.template_box(image, "ready_button", 0.90)
            if box is None and reused:
                # 缓存帧只用于加速肯定匹配；若没看到按钮，必须再采一张新图，
                # 避免拿过期画面把“按钮缺失”误判成已经准备完毕。
                image = self.capture()
                reused = False
                box = self.template_box(image, "ready_button", 0.90)
            self._startup_record(image, "ready-before-click", attempt=attempt + 1,
                                 ready_visible=box is not None, cached_preparation=reused)
            if box is None:
                image = self._wait_for_ready_button_or_transition(image)
                box = self.template_box(image, "ready_button", 0.90)
            left, top, width, height = box
            print(
                "CooperativeLive ready_click "
                f"attempt={attempt + 1} "
                f"reused_preparation_image={str(reused).lower()}",
                flush=True,
            )
            self.click((left + width // 2, top + height // 2))
            delivery = self.watch_ready_delivery_after_click()
            if delivery == "receipt-unknown":
                image = self._wait_for_ready_button_or_transition(self._ready_delivery_image)
                self._ready_delivery_image = None
                continue
            if delivery != "still-visible":
                print(
                    "CooperativeLive ready=confirmed "
                    f"attempt={attempt + 1} delivery={delivery}",
                    flush=True,
                )
                return delivery
            image = None
        raise RuntimeError("点击准备完毕后按钮仍在，触控可能未送达")

    def _wait_for_ready_button_or_transition(self, image):
        deadline = getattr(self, "_automatic_preparation_deadline", None)
        if deadline is None:
            deadline = time.monotonic() + AUTOMATIC_PREPARATION_SECONDS
        while True:
            if self.stopped():
                raise InterruptedError("用户已停止任务")
            check_preplay_connection_failed(self, image)
            if self.visible(image, "member_exit_title", 0.93):
                raise MemberExited("协力成员退出房间")
            if self.template_box(image, "ready_button", 0.90) is not None:
                return image
            state = "preparation-page" if self._preparation_page_difficulty(image) is not None else None
            self._observe_preparation_countdown(state, image)
            if time.monotonic() >= deadline:
                raise _AutomaticPreparationTransition(image, "countdown-expired")
            time.sleep(0.1)
            image = self.capture()

    def watch_ready_delivery_after_click(
        self,
        timeout: float = READY_DELIVERY_OBSERVE_SECONDS,
    ) -> str:
        """点击后高频观察送达，避免固定睡眠吞掉短黑场转场。"""
        started_at = time.monotonic()
        deadline = started_at + float(timeout)
        last_ready_visible = True
        while time.monotonic() < deadline:
            if self.stopped():
                raise InterruptedError("用户已停止任务")
            image = self.capture()
            check_preplay_connection_failed(self, image)
            if self.visible(image, "member_exit_title", 0.93):
                self._startup_record(image, "ready-delivery", member_exit=True)
                self.dismiss_member_exit()
                raise MemberExited("协力成员退出房间")
            if _frame_is_black_transition(image):
                outcome = "black"
            else:
                if self.template_box(image, "ready_button", 0.90) is not None:
                    last_ready_visible = True
                    self._startup_record(image, "ready-delivery", ready_visible=True, black=False)
                    time.sleep(0.05)
                    continue
                # 按钮瞬时遮挡也继续观察，恢复后仍可按既有三次预算重试。
                last_ready_visible = False
                state = "preparation-page" if self._preparation_page_difficulty(image) is not None else None
                self._observe_preparation_countdown(state, image)
                time.sleep(0.05)
                continue
            elapsed_ms = (time.monotonic() - started_at) * 1000.0
            self._startup_record(image, "ready-delivery", outcome=outcome, black=outcome == "black",
                                 ready_visible=False, elapsed_ms=elapsed_ms)
            print(
                "CooperativeLive ready_delivery "
                f"outcome={outcome} elapsed_ms={elapsed_ms:.1f} "
                f"timeout_s={float(timeout):.3f}",
                flush=True,
            )
            return outcome
        outcome = "still-visible" if last_ready_visible else "receipt-unknown"
        if outcome == "receipt-unknown":
            self._ready_delivery_image = image
        print(
            f"CooperativeLive ready_delivery outcome={outcome} "
            f"elapsed_ms={(time.monotonic() - started_at) * 1000.0:.1f} "
            f"timeout_s={float(timeout):.3f}",
            flush=True,
        )
        return outcome

    def make_final_cover_entry_resolver(self) -> FinalCoverResolver | None:
        """构造准备后封面转场识别器，只接受与本局身份一致的稳定封面。"""
        run = current_live_run()
        if run is None:
            return None
        return FinalCoverResolver(
            difficulty=run.difficulty,
            observed_level=run.song_level,
            observed_title=run.song_title,
            observed_title_confidence=float(run.song_title_confidence or 0.0),
            trust_preparation_identity=preparation_identity_is_trusted(run, run.difficulty),
            preparation_song_fingerprint=getattr(run, "song_id", None),
            repository=LocalChartRepository(
                PROJECT_ROOT / "resource" / "charts"
            ),
            reject_member_loading=self.settings["cooperative_member_loading_guard_enabled"],
            allow_full=False,
            allow_missing_level=not getattr(self, "_preparation_gates_complete", False),
        )

    def watch_member_exit_before_black(
        self,
        timeout: float = MEMBER_DOWNLOAD_TIMEOUT_SECONDS,
        *,
        initial_image=None,
        continue_after_black: bool = False,
    ) -> str:
        """准备完毕到黑场转场之间的成员退出弹窗窗口。

        点击“准备完毕”后、进入演奏的整屏黑场之前，其他成员退出时仍会弹出
        “错误/由于XX退出房间。”；此时已离开房间等待页，常规 wait_for 的
        成员退出检测不再覆盖，弹窗会挡住转场导致整局卡死。这里高频轮询到
        黑场出现为止：看到弹窗就点“确定”并按成员退出策略处理；看到黑场
        说明转场已开始，弹窗不再可能，立即退出本窗口。若短黑场漏检，连续
        两帧稳定且能由本局难度、等级、标题共同确认的最终封面也可证明正常
        转场，并把该证据直接交给演奏入口。加载页和准备页可能误中生命条、
        判定线及局部动态，不能抢先结束封面检测；60 秒超时仍安全跳车并停止。
        """
        # 每局准备后窗口都从空白动态基线开始，绝不能让上一局未完成的局部
        # 变化跨局累积成“已错过转场”的第二次证据。
        self.playfield_entry_evidence.reset()
        started_at = time.monotonic()
        deadline = started_at + float(timeout)
        black_seen = False

        def finish(outcome: str) -> str:
            elapsed_ms = (time.monotonic() - started_at) * 1000.0
            print(
                "CooperativeLive ready_transition "
                f"outcome={outcome} elapsed_ms={elapsed_ms:.1f} "
                f"timeout_s={float(timeout):.3f}",
                flush=True,
            )
            return outcome

        while time.monotonic() < deadline:
            if self.stopped():
                raise InterruptedError("用户已停止任务")
            image = initial_image if initial_image is not None else self.capture()
            initial_image = None
            if _frame_is_black_transition(image):
                self._startup_record(image, "ready-transition", black=True, outcome="black")
                # 整屏黑场转场已经开始，成员退出弹窗窗口已过。
                if not continue_after_black:
                    return finish("black")
                black_seen = True
                self._preparation_cover_resolver = None
                time.sleep(0.1)
                continue
            if black_seen and self._preparation_page_difficulty(image) is not None:
                # 单次暗帧后若实拍证明仍在准备页，继续保留开演前成员退出窗口。
                black_seen = False
            if not black_seen:
                check_preplay_connection_failed(self, image)
            if not black_seen and self.visible(image, "member_exit_title", 0.93):
                self._startup_record(image, "ready-transition", member_exit=True)
                finish("member-exit")
                self.dismiss_member_exit()
                raise MemberExited("协力成员退出房间")
            reason = self._observe_preparation_cover(image)
            if reason == "final-cover-unverified":
                raise self._unverified_cover_failure()
            if reason == "final-cover":
                return finish(reason)
            # 封面未确认时持续检测；成员加载与局部动画不能替代本局歌曲身份。
            self.playfield_entry_evidence.reset()
            time.sleep(0.1)
        finish("timeout")
        if not getattr(self, "_preparation_gates_complete", False):
            diagnostic = cover_diagnostic(getattr(self, "_preparation_cover_resolver", None))
            raise FinalCoverStartupFailure(
                "最终封面观察超时，未能实读本局实际难度与匹配 Profile；"
                f"封面候选={diagnostic['candidate_song_id']}，识别状态={diagnostic['reason']}；未启动演奏输入")
        self.jump_after_download_timeout()

    def wait_for_life_depleted_after_missed_transition(
        self,
        initial_image: np.ndarray,
        *,
        timeout: float = MEMBER_DOWNLOAD_TIMEOUT_SECONDS,
    ) -> None:
        """错过黑场后只监控生命归零，绝不在歌曲中段启动演奏引擎。"""
        guard = LifeGuard(confirm_frames=3)
        started_at = time.monotonic()
        deadline = started_at + float(timeout)
        image = initial_image
        visible_samples = 0
        invisible_samples = 0

        while time.monotonic() < deadline:
            if self.stopped():
                raise InterruptedError("用户已停止任务")
            reading = self.detector.detect(image)
            if reading.visible:
                visible_samples += 1
            else:
                invisible_samples += 1
            status = guard.update(reading)
            if status is LifeStatus.DEAD:
                print(
                    "CooperativeLive missed_transition_life_monitor "
                    "outcome=life-depleted "
                    f"elapsed_ms={(time.monotonic() - started_at) * 1000.0:.1f} "
                    f"minimum_value={guard.minimum} "
                    f"visible_samples={visible_samples} "
                    f"invisible_samples={invisible_samples}",
                    flush=True,
                )
                self.jump_after_startup_failure(
                    "准备完毕后错过开演转场，已确认生命归零并退后台返回游戏"
                )
            time.sleep(0.2)
            image = self.capture()

        print(
            "CooperativeLive missed_transition_life_monitor "
            "outcome=timeout "
            f"elapsed_ms={(time.monotonic() - started_at) * 1000.0:.1f} "
            f"minimum_value={guard.minimum} "
            f"alive_confirmed={guard.alive_confirmed} "
            f"visible_samples={visible_samples} "
            f"invisible_samples={invisible_samples}",
            flush=True,
        )
        self.jump_after_startup_failure(
            "准备完毕后错过开演转场，生命监控超时，已退后台返回游戏"
        )

    def jump_after_startup_failure(self, reason: str) -> None:
        """从无法安全启动演奏的协力局退后台并返回游戏，然后停止任务。"""
        if self.stopped():
            raise InterruptedError("用户已停止任务")
        require_game_foreground(self.controller)
        if self.stopped():
            raise InterruptedError("用户已停止任务")
        self.controller.post_click_key(3).wait()
        time.sleep(0.6)
        if self.stopped():
            raise InterruptedError("用户已停止任务")
        self.controller.post_start_app(GAME_PACKAGE).wait()
        deadline = time.monotonic() + 12.0
        foreground_confirmed = False
        while time.monotonic() < deadline:
            if self.stopped():
                raise InterruptedError("用户已停止任务")
            if foreground_package(self.controller) == GAME_PACKAGE:
                foreground_confirmed = True
                break
            time.sleep(0.5)
        if self.stopped():
            raise InterruptedError("用户已停止任务")
        reason = f"{reason}；请手动跳车"
        record_failure_reason(reason)
        print(
            "CooperativeLive startup_jump "
            f"foreground_confirmed={str(foreground_confirmed).lower()} "
            f"reason={reason}",
            flush=True,
        )
        raise JumpOutUnavailable(reason)

    def jump_after_download_timeout(self) -> None:
        reason = "成员下载超过60秒仍未进入演出，已退后台并尝试返回游戏"
        self.jump_after_startup_failure(reason)

    def wait_for_playfield(self) -> None:
        state, _ = self.wait_for(
            ("playfield",),
            timeout=MEMBER_DOWNLOAD_TIMEOUT_SECONDS,
            interval=0.2,
        )
        if state != "playfield":
            self.jump_after_download_timeout()
        print("CooperativeLive member_download=complete playfield_visible=true", flush=True)

    def play(self) -> bool:
        params = cooperative_play_params(
            self.settings,
            effective_difficulty=getattr(
                self,
                "effective_difficulty",
                str(self.settings.get("difficulty", "Expert")),
            ),
        )
        success = RealtimeProfilePlay().run_for_flow(
            self.context, self.action_argv(params)
        )
        if self.stopped():
            raise InterruptedError("用户已停止任务")
        run = current_live_run()
        if run is not None and bool(run.disconnect_jump_requested):
            # 生命归零：不再自动跳车（门禁/弹窗在不同设备上不可靠）。
            # 回主页 → 切回游戏 → 直接结束任务，提示用户手动跳车。
            self.controller.post_click_key(3).wait()
            time.sleep(0.6)
            if self.stopped():
                raise InterruptedError("用户已停止任务")
            self.controller.post_start_app(GAME_PACKAGE).wait()
            time.sleep(0.8)
            if self.stopped():
                raise InterruptedError("用户已停止任务")
            raise JumpOutUnavailable("生命归零，请手动跳车后重试")
        if not success:
            return False
        return True

    def wait_for_post_score_destination(
        self,
        names: tuple[str, ...],
        *,
        timeout: float,
    ) -> str | None:
        """Recognise a result exit before any post-Back corner tap.

        Cooperative result pages do not have a fixed count.  ``room_search``
        and ``live_entry`` are local templates; the home marker reuses the
        same pipeline recogniser as task startup so its proven 0.82 threshold
        remains the single source of truth.
        """
        # 演出结束后的结算页面不会再出现“成员退出”弹窗；此处关闭该检查，
        # 避免结算导航被残留模板命中打断，把弹窗处理限制在房间/准备阶段。
        # 一帧同时检查出口和剧情，不为尚未到达的房间页空等两轮超时。
        self._post_score_refresh = True
        try:
            state, image = self.wait_for(
                names, timeout=0.0, detect_member_exit=False,
            )
        finally:
            self._post_score_refresh = False
        if state is not None:
            self._quit_cancel_home_pending = False
            return state
        if self.pipeline_box(image, "CooperativeHomeMarker") is not None:
            self._quit_cancel_home_pending = False
            return "home"
        # 该确认框提供主页到达证据；取消后复核弹窗消失，再按主页终点收尾。
        # 若仍返回剧情状态且主页模板漏识别，外层可能再次按 BACK 打开弹窗。
        quit_box = self.pipeline_box(image, "QuitConfirmCancel")
        if quit_box is None and getattr(self, "_quit_cancel_home_pending", False):
            # 取消动画可能跨越多帧；弹窗消失后消费之前的主页证据，期间不发 BACK。
            self._quit_cancel_home_pending = False
            return "home"
        if quit_box is not None:
            self.click(
                (
                    int(quit_box.x + quit_box.w // 2),
                    int(quit_box.y + quit_box.h // 2),
                )
            )
            self._quit_cancel_home_pending = True
            self._post_score_refresh = True
            try:
                after_cancel = self.capture()
            finally:
                self._post_score_refresh = False
            if self.pipeline_box(after_cancel, "QuitConfirmCancel") is not None:
                return "story"
            self._quit_cancel_home_pending = False
            return "home"
        if handle_story_page(
            image, recognise=self.pipeline_box, click=self.click,
            stopping=self.stopped,
        ):
            return "story"
        return None

    def advance_post_score_once(
        self,
        names: tuple[str, ...],
        *,
        inspect_timeout: float,
    ) -> str | None:
        """完整执行安全像素→BACK→安全像素后再识别终点。"""
        def before_input() -> None:
            if self.stopped():
                raise InterruptedError("用户已停止任务")
            require_game_foreground(self.controller)

        accelerated_back(
            lambda: self.controller,
            before_input=before_input,
            phase="post-score",
            log_prefix="CooperativeResult",
        )
        return self.wait_for_post_score_destination(
            names,
            timeout=inspect_timeout,
        )

    def navigate_to_cooperative_room_selection(self, origin: str) -> None:
        """Explicitly recover Home/live-select into cooperative room select."""
        deadline = time.monotonic() + 30.0
        next_home_click_at = 0.0
        stamina_home_allocated = False
        next_entry_click_at = 0.0
        while time.monotonic() < deadline:
            image = self.capture()
            if self.visible(image, "room_search"):
                print(
                    "CooperativeLive state=room-selection "
                    f"reentry_from={origin} confirmed=true",
                    flush=True,
                )
                return

            quit_box = self.pipeline_box(image, "QuitConfirmCancel")
            if quit_box is not None:
                # 弹窗会挡住主页“演出”按钮；点取消后再重试导航。
                self.click(
                    (
                        int(quit_box.x + quit_box.w // 2),
                        int(quit_box.y + quit_box.h // 2),
                    )
                )
                time.sleep(0.5)
                continue

            close_box = self.pipeline_box(image, "CooperativeNavigationClose")
            if close_box is not None:
                self.click(
                    (
                        int(close_box.x + close_box.w // 2),
                        int(close_box.y + close_box.h // 2),
                    )
                )
                time.sleep(0.5)
                continue

            if self.pipeline_box(image, "CooperativeHomeMarker") is not None:
                now = time.monotonic()
                if now >= next_home_click_at:
                    if not stamina_home_allocated:
                        allocation_started = time.monotonic()
                        allocate_flow_home(self)
                        # 补充有自己的受限等待，不侵占原有主页到房间选择页的导航预算。
                        deadline += max(0.0,time.monotonic()-allocation_started)
                        stamina_home_allocated = True
                        now = time.monotonic()
                    self.click(HOME_LIVE_POINT)
                    next_home_click_at = now + 2.0
                    print(
                        "CooperativeLive state=home action=open-live-for-next-round",
                        flush=True,
                    )
                time.sleep(0.35)
                continue

            entry_box = self.template_box(image, "live_entry")
            if entry_box is not None:
                now = time.monotonic()
                if now >= next_entry_click_at:
                    x, y, width, height = entry_box
                    self.click((x + width // 2, y + height // 2))
                    next_entry_click_at = now + 2.0
                    print(
                        "CooperativeLive state=live-select "
                        "action=open-cooperative-for-next-round",
                        flush=True,
                    )
                time.sleep(0.35)
                continue

            time.sleep(0.35)
        raise RuntimeError(
            "已离开协力结算，但30秒内未能重新进入协力房间选择页"
        )

    def return_to_room_selection(self) -> None:
        deadline = time.monotonic() + POST_SCORE_NAVIGATION_TIMEOUT_SECONDS
        attempts = 0
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError("协力结算推进60秒后仍未返回房间选择页面")
            state = self.wait_for_post_score_destination(
                ("room_search", "live_entry"),
                timeout=min(2.0, remaining),
            )
            if state == "story":
                continue
            if state == "room_search":
                print(
                    "CooperativeLive state=room-selection "
                    "result_navigation=complete",
                    flush=True,
                )
                return
            if state in {"home", "live_entry"}:
                self.navigate_to_cooperative_room_selection(state)
                return

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError("协力结算推进60秒后仍未返回房间选择页面")
            state = self.advance_post_score_once(
                ("room_search", "live_entry"),
                inspect_timeout=min(2.0, remaining),
            )
            attempts += 1
            print(
                "CooperativeLive state=post-score "
                "action=corner-back-corner-recognise"
                f" attempt={attempts}",
                flush=True,
            )
            if state == "room_search":
                print(
                    "CooperativeLive state=room-selection "
                    "result_navigation=complete",
                    flush=True,
                )
                return
            if state in {"home", "live_entry"}:
                self.navigate_to_cooperative_room_selection(state)
                return

    def stay_in_room(self) -> None:
        method = str(self.settings.get("entry_method", "normal"))
        if method not in {"friend", "private", "host_invite_all"}:
            raise ValueError("留在房间仅适用于创建并邀请好友、好友邀请或房间号入房")
        deadline = time.monotonic() + POST_SCORE_NAVIGATION_TIMEOUT_SECONDS
        result_back_attempts = 0
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError(
                    "协力结算推进60秒后仍未出现是否留在同一房间的提示"
                )
            state = self.wait_for_post_score_destination(
                ("repeat_room_title", "room_search", "live_entry"),
                timeout=min(2.0, remaining),
            )
            if state == "story":
                continue
            if state == "repeat_room_title":
                break
            if state in {"home", "room_search", "live_entry"}:
                raise RuntimeError(
                    "未出现是否留在同一房间的提示，当前房间已经结束"
                )
            # 结算页数量不固定。每次先完整执行三步节拍，再检查最终房间弹窗；
            # 未到终点时继续下一轮，不识别任何中间结算页面。
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError(
                    "协力结算推进60秒后仍未出现是否留在同一房间的提示"
                )
            state = self.advance_post_score_once(
                ("repeat_room_title", "room_search", "live_entry"),
                inspect_timeout=min(2.0, remaining),
            )
            result_back_attempts += 1
            print(
                "CooperativeLive state=post-score "
                "action=corner-back-corner-recognise"
                f" attempt={result_back_attempts}",
                flush=True,
            )
            if state == "repeat_room_title":
                break
            if state in {"home", "room_search", "live_entry"}:
                raise RuntimeError(
                    "未出现是否留在同一房间的提示，当前房间已经结束"
                )
        # The exact repeat-room popup is visually identified above.  Its pink
        # “是” button is centred at (768, 447) on the canonical 1280x720 UI.
        self.click((768, 447))
        time.sleep(0.8)
        state, _ = self.wait_for(
            ("room_wait", "song_unspecified", "ready_button"),
            timeout=15.0,
        )
        if state is None:
            raise RuntimeError("已选择留在房间，但未返回协力房间等候界面")
        print("CooperativeLive repeat_room=stay confirmed=true", flush=True)

    def run_attempt(self, reuse_room: bool = False) -> bool:
        if self.stopped():
            raise InterruptedError("用户已停止任务")
        # 入场可能在 prepare 之前失败，必须先隔离上局的身份、完成和录像凭据。
        requested = str(self.settings.get("difficulty", "Expert"))
        reset_live_run(mode="cooperative", difficulty=requested,
            requested_difficulty=requested, prepared_for_play=False)
        self._song_choice_observed_at = None
        self._preparation_observed_at = None
        self._automatic_preparation_deadline = None
        self._automatic_start_transition = None
        self._preparation_cover_resolver = None
        self._preparation_gates_complete = False
        self._room_observation_confirmed = False
        self._preparation_cover_signature = None
        self._last_cover_frame_key = None
        self._preparation_page_frame_key = None
        self._ready_delivery_image = None
        self._observing_preparation_countdown = False
        self._room_entry_evidence = None
        try:
            task_id = getattr(self, "task_id", None)
            if task_id is None:
                task_id = getattr(getattr(getattr(self, "stamina_argv", None),
                    "task_detail", None), "task_id", None)
            self._room_entry_evidence = RoomEntryEvidence(
                self.settings, "cooperative", task_id, TEMPLATE_POSITIONS,
            )
        except Exception as exc:
            print(f"RoomEntry diagnostics_warning={type(exc).__name__}: {exc}", flush=True)
        self._room_entry_wait_pending = True
        outcome = "failed"
        try:
            if not reuse_room:
                self.enter_room()
            elif str(self.settings.get("entry_method")) == "host_invite_all":
                self.start_host_room()
            if reuse_room:
                # 留房入口只由上局已确认的留房结果进入，本局仍重建全部封面凭据。
                self._room_observation_confirmed = True
            if self._room_entry_evidence is not None:
                self._room_entry_evidence.phase = "song-choice"
            self.wait_for_preparation()
            if self.stopped():
                raise InterruptedError("用户已停止任务")
            self._room_entry_wait_pending = False
            self.prepare()
            if self.stopped():
                raise InterruptedError("用户已停止任务")
            success = self.play()
            outcome = "completed" if success else "failed"
            return success
        except InterruptedError:
            outcome = "stopped"
            raise
        except (MemberExited, JumpOutUnavailable, RoomEntryTransient):
            mark_uncertain(getattr(self, "stamina_argv", None))
            outcome = "stopped" if self.stopped() else "startup-failed"
            raise
        except FinalCoverStartupFailure:
            mark_uncertain(getattr(self, "stamina_argv", None))
            # 已定性的启动失败不能再凭另一张弹窗截图转换成成员退出或重连。
            if self.stopped():
                outcome = "stopped"
                raise InterruptedError("用户已停止任务")
            raise
        except Exception as exc:
            if self.stopped():
                outcome = "stopped"
                raise InterruptedError("用户已停止任务") from exc
            mark_uncertain(getattr(self, "stamina_argv", None))
            # 只接收显式房间观察窗口产生的 MemberExited；普通准备/演奏异常
            # 必须保留最初完整性原因，禁止再用通用“错误”标题改写分类。
            raise
        finally:
            recorder = getattr(self, "_startup_recorder", None)
            if recorder is not None:
                try:
                    recorder.close(outcome)
                except Exception as exc:
                    print(f"CooperativeStartup diagnostics_warning={type(exc).__name__}: {exc}", flush=True)
                self._startup_recorder = None
            try:
                if self._room_entry_evidence is not None:
                    self._room_entry_evidence.close(PROJECT_ROOT / "debug" / "recordings", outcome)
            except Exception as exc:
                print(f"RoomEntry diagnostics_warning={type(exc).__name__}: {exc}", flush=True)
            finally:
                self._room_entry_evidence = None

    def recover_after_play_failure(self, reason: str, *, restart_limit: int = 2) -> None:
        """完整清理失败单局并从主页重新进入协力，禁止在旧会话中续跑。"""
        if self.stopped():
            raise InterruptedError("用户已停止任务")
        discard_prearmed_backend("cooperative-play-retry")
        recovery_params = {
            "home_node": "CooperativeHomeMarker",
            "modal_cancel_nodes": ["QuitConfirmCancel"],
            "click_nodes": [
                "AutoLiveLoginTap",
                "AutoLiveLoginNext",
                "AutoLiveCommonClose",
                "AutoLiveStorySkipConfirmLarge",
                "AutoLiveStorySkipConfirm",
                "AutoLiveStorySkip",
                "AutoLiveStoryMenu",
            ],
            "escape_interval_ms": 1500,
            "escape_timeout_ms": 60000,
            "restart_limit": restart_limit,
            "restart_wait_ms": 5000,
            "startup_grace_ms": 12000,
            "login_start_node": "AutoLiveLoginScreenMarker",
            "login_start_target": [640, 635],
            "login_marker_priority_attempts": 3,
            "escape_after_login_start": True,
            "package": GAME_PACKAGE,
        }
        argv = SimpleNamespace(
            custom_action_param=json.dumps(
                recovery_params,
                ensure_ascii=False,
            )
        )
        recovered = CommonRecover().run(self.context, argv)
        if self.stopped():
            raise InterruptedError("用户已停止任务")
        if not recovered:
            raise RuntimeError(
                f"协力单局失败后无法恢复主页：{reason}"
            )
        self.navigate_to_cooperative_room_selection("home")

    def verify_preplay_recovery(self):
        wait_for_preplay_recovery_page(self, "room_wait", "CooperativeHomeMarker")

    def recover_room_preparation_timeout(self, reason: str) -> None:
        """候选路径最多重启一次；必须确认主页及房间选择页后才能重入。"""
        discard_prearmed_backend("preplay-room-recovery")
        self.verify_preplay_recovery()
        self.recover_after_play_failure(reason, restart_limit=1)

    def handle_member_exit(self, reconnects: int) -> int:
        if self.stopped():
            raise InterruptedError("用户已停止任务")
        # 兼容旧 fail/max_reconnects 保存值，但成员退出不再终止尚未完成的任务。
        discard_prearmed_backend("cooperative-member-exit")
        try:
            self.dismiss_member_exit()
        except RoomEntryTransient as exc:
            # 弹窗在分类与再次截图间变化时仍按明确连接失败恢复，不能逃出外层重试。
            self.recover_room_preparation_timeout(str(exc))
            return reconnects + 1
        if self.stopped():
            raise InterruptedError("用户已停止任务")
        self.verify_preplay_recovery()
        reconnects += 1
        print(f"CooperativeLive member_exit=reconnect attempt={reconnects}", flush=True)
        # 成员退出弹窗关闭后，游戏往往还停留在结算页，不能直接要求
        # “房间选择页”出现。先把剩余结算页推进回房间/主页；仍失败则走
        # 主页恢复再重进，避免因为识别不到房间页把整个任务报错停掉。
        try:
            self.return_to_room_selection()
        except MemberExited:
            try:
                self.recover_room_preparation_timeout("成员退出弹窗反复出现")
            except InterruptedError:
                raise
            except Exception as recovery_error:
                raise RuntimeError(
                    "成员退出后恢复失败："
                    f"{type(recovery_error).__name__}: {recovery_error}"
                ) from recovery_error
        except InterruptedError:
            raise
        except Exception as exc:
            try:
                self.recover_room_preparation_timeout(
                    f"成员退出后未回到房间：{type(exc).__name__}: {exc}"
                )
            except InterruptedError:
                raise
            except Exception as recovery_error:
                raise RuntimeError(
                    "成员退出后恢复失败："
                    f"{type(recovery_error).__name__}: {recovery_error}"
                ) from recovery_error
        return reconnects

    def run(self) -> bool:
        total = int(self.settings.get("count", 1))
        completed = 0
        reconnects = 0
        reuse_room = False
        play_failures = 0
        room_timeouts = 0
        retry_count = max(
            0,
            min(99, int(self.settings.get("play_failure_retry_count", 0))),
        )
        def recover_completed_round(reason):
            try:
                self.recover_after_play_failure(reason)
            except InterruptedError:
                raise
            except Exception as exc:
                print(f"CooperativeLive post_result_warning={type(exc).__name__}: {exc}", flush=True)

        while total == 0 or completed < total:
            if self.context.tasker.stopping:
                return True
            print(
                f"CooperativeLive round={completed + 1}/{total or '无限'} "
                f"reuse_room={str(reuse_room).lower()}",
                flush=True,
            )
            try:
                mark_stamina_settled(getattr(self, "stamina_argv", None), completed)
                if prepare_stamina_round(self, None if total == 0 else total-completed):
                    reuse_room = False
                success = self.run_attempt(reuse_room=reuse_room)
                if not success:
                    mark_uncertain(getattr(self, "stamina_argv", None))
            except StaminaTaskError as exc:
                if self.stopped():
                    return True
                record_failure_reason(str(exc))
                return False
            except MemberExited:
                if self.stopped():
                    return True
                next_reconnects = self.handle_member_exit(reconnects)
                if next_reconnects is None:
                    return False
                reconnects = next_reconnects
                rematch_backoff(self, reconnects)
                reuse_room = False
                continue
            except JumpOutUnavailable as exc:
                if self.stopped():
                    return True
                # 已执行安全跳车，或现有自动化无法继续处理时直接结束任务。
                record_failure_reason(str(exc))
                print(
                    f"[任务][协力演出][流程][ERROR] {exc}",
                    flush=True,
                )
                return False
            except RoomEntryTransient as exc:
                if self.stopped():
                    return True
                room_timeouts += 1
                print(f"CooperativeLive room_retry=home-recovery attempt={room_timeouts} reason={exc}", flush=True)
                self.recover_room_preparation_timeout(str(exc))
                rematch_backoff(self, room_timeouts)
                reuse_room = False
                continue
            except InterruptedError:
                raise
            except FinalCoverIdentityConflict as exc:
                if self.stopped():
                    return True
                # 身份硬冲突禁止重试或继续输入，但不能绕过启动失败的手动跳车提示。
                reason = f"{type(exc).__name__}: {exc}"
                try:
                    self.jump_after_startup_failure(reason)
                except InterruptedError:
                    raise
                except JumpOutUnavailable as jump_exc:
                    if self.stopped():
                        return True
                    record_failure_reason(str(jump_exc))
                except Exception as jump_error:
                    if self.stopped():
                        return True
                    # 前后台切换自身失败时仍保留最初的身份原因，不能掩盖现场故障。
                    record_failure_reason(
                        f"{reason}；跳车切换失败：{type(jump_error).__name__}: "
                        f"{jump_error}；请手动跳车"
                    )
                else:
                    if self.stopped():
                        return True
                    record_failure_reason(reason)
                return False
            except Exception as exc:
                if self.stopped():
                    return True
                if play_failures >= retry_count:
                    if isinstance(exc, FinalCoverStartupFailure):
                        # 最终封面阶段无法确认本局歌曲/身份（身份冲突、标题未确认、
                        # 封面等待 60 秒超时等）会让机器人一直不出手、把血打空；重试
                        # 预算耗尽后按启动失败跳车：退后台返回游戏并结束任务，由用户
                        # 手动跳车，避免把机器人留在没法演奏的演出里。
                        try:
                            self.jump_after_startup_failure(
                                f"{type(exc).__name__}: {exc}；"
                                "已退后台并尝试返回游戏，任务结束"
                            )
                        except JumpOutUnavailable as jump_exc:
                            if self.stopped():
                                return True
                            print(
                                f"[任务][协力演出][流程][ERROR] {jump_exc}",
                                flush=True,
                            )
                            return False
                    raise
                play_failures += 1
                reason = f"{type(exc).__name__}: {exc}"
                try:
                    append_current_run_event(
                        PROJECT_ROOT,
                        "retry",
                        "scheduled",
                        details={
                            "mode": "cooperative",
                            "attempt": play_failures + 1,
                            "attempt_limit": retry_count + 1,
                            "reason": reason,
                        },
                    )
                except Exception as evidence_error:
                    print(
                        "CooperativeLive retry_evidence_failed="
                        f"{type(evidence_error).__name__}: {evidence_error}",
                        flush=True,
                    )
                print(
                    "CooperativeLive play_retry=true "
                    f"attempt={play_failures + 1}/{retry_count + 1} "
                    f"reason={reason}",
                    flush=True,
                )
                self.recover_after_play_failure(reason)
                reuse_room = False
                continue
            if self.context.tasker.stopping:
                return True
            if not success:
                if play_failures >= retry_count:
                    return False
                play_failures += 1
                reason = "RealtimeProfilePlay 返回失败"
                try:
                    append_current_run_event(
                        PROJECT_ROOT,
                        "retry",
                        "scheduled",
                        details={
                            "mode": "cooperative",
                            "attempt": play_failures + 1,
                            "attempt_limit": retry_count + 1,
                            "reason": reason,
                        },
                    )
                except Exception as evidence_error:
                    print(
                        "CooperativeLive retry_evidence_failed="
                        f"{type(evidence_error).__name__}: {evidence_error}",
                        flush=True,
                    )
                print(
                    "CooperativeLive play_retry=true "
                    f"attempt={play_failures + 1}/{retry_count + 1} "
                    f"reason={reason}",
                    flush=True,
                )
                self.recover_after_play_failure(reason)
                reuse_room = False
                continue

            completed += 1
            self._stamina_remaining = None if total == 0 else total-completed
            play_failures = 0
            reconnects = 0
            room_timeouts = 0
            callback = getattr(self, "progress_callback", None)
            if callback is not None:
                try:
                    callback(completed, total)
                except Exception as exc:
                    print(f"CooperativeLive progress_warning={type(exc).__name__}: {exc}", flush=True)
            if self.context.tasker.stopping:
                return True
            is_last = total > 0 and completed >= total

            if should_stay_in_room(self.settings):
                try:
                    self.stay_in_room()
                except MemberExited:
                    if is_last:
                        try:
                            self.dismiss_member_exit()
                        except InterruptedError:
                            raise
                        except Exception as exc:
                            print(
                                "CooperativeLive post_score_warning="
                                f"{type(exc).__name__}: {exc}",
                                flush=True,
                            )
                        print(
                            "CooperativeLive requested_count=complete "
                            "member_exit=no_reentry",
                            flush=True,
                        )
                        return True
                    recover_completed_round("已完成演出后成员退出")
                    reuse_room = False
                    continue
                except InterruptedError:
                    raise
                except Exception as exc:
                    if is_last:
                        print(
                            "CooperativeLive stay_skipped last_round=true "
                            f"reason={type(exc).__name__}: {exc}",
                            flush=True,
                        )
                        return True
                    print(
                        "CooperativeLive stay=recover "
                        f"reason={type(exc).__name__}: {exc}",
                        flush=True,
                    )
                    recover_completed_round(
                        f"结算后未返回房间：{type(exc).__name__}: {exc}"
                    )
                    reuse_room = False
                    continue
                if not is_last and str(self.settings.get("entry_method")) == "host_invite_all":
                    self.friend_machine.begin_next_round(
                        completed_round_token=f"{self.task_id}:completed:{completed}"
                    )
                reuse_room = True
            elif not is_last:
                try:
                    self.return_to_room_selection()
                except MemberExited:
                    recover_completed_round("已完成演出后成员退出")
                except InterruptedError:
                    raise
                except Exception as exc:
                    # 本局已经计入完成；结算页面没有走回房间时恢复主页并继续
                    # 下一局，而不是把识别失败当成整个任务的致命错误。
                    print(
                        "CooperativeLive post_score=recover "
                        f"reason={type(exc).__name__}: {exc}",
                        flush=True,
                    )
                    recover_completed_round(
                        f"结算后未返回房间：{type(exc).__name__}: {exc}"
                    )
                reuse_room = False
        return True


@AgentServer.custom_action("CooperativeLiveConfigure")
class CooperativeLiveConfigure(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        if context.tasker.stopping:
            return True
        try:
            settings = configure_cooperative_settings(
                json.loads(argv.custom_action_param or "{}")
            )
            print(f"CooperativeLive configured={settings}", flush=True)
            return True
        except Exception as exc:
            record_failure_reason(f"协力演出选项无效：{type(exc).__name__}: {exc}")
            safe_traceback()
            return False


@AgentServer.custom_action("CooperativeLiveFlow")
class CooperativeLiveAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        try:
            if context.tasker.stopping:
                return True
            settings = current_cooperative_settings()
            runtime_options = RealtimeProfileStore(
                PROJECT_ROOT / "profiles"
            ).runtime_options()
            settings["cooperative_member_loading_guard_enabled"] = runtime_options[
                "cooperative_member_loading_guard_enabled"
            ]
            settings["play_failure_retry_count"] = int(
                runtime_options.get("play_failure_retry_count", 1)
            )
            preflight_error = cooperative_profile_preflight(
                context, str(settings["difficulty"])
            )
            if preflight_error is not None:
                record_failure_reason(preflight_error)
                print(
                    f"[任务][协力演出][流程][ERROR] {preflight_error}",
                    flush=True,
                )
                return False

            def progress_argv(phase: str, total: int):
                return SimpleNamespace(
                    custom_action_param=json.dumps(
                        {
                            "task_name": "CooperativeLive",
                            "label": "协力演出",
                            "total": total,
                            "phase": phase,
                        },
                        ensure_ascii=False,
                    ),
                    task_detail=getattr(argv, "task_detail", None),
                    node_name=getattr(argv, "node_name", "CooperativeRun"),
                )

            total = int(settings["count"])
            try:
                if not TaskProgress().run(context, progress_argv("start", total)):
                    print("RealtimeLive progress_warning=start-report-failed", flush=True)
            except InterruptedError:
                raise
            except Exception as exc:
                if context.tasker.stopping:
                    return True
                print(f"RealtimeLive progress_warning={type(exc).__name__}: {exc}", flush=True)


            def report_progress(_completed: int, expected_total: int) -> None:
                if not TaskProgress().run(
                    context,
                    progress_argv("completed", expected_total),
                ):
                    raise RuntimeError("协力演出次数进度记录失败")

            return CooperativeLiveFlow(
                context,
                settings,
                progress_callback=report_progress,
                stamina_argv=argv,
                task_id=cooperative_task_id(argv),
            ).run()
        except InterruptedError:
            return True
        except Exception as exc:
            if context.tasker.stopping:
                return True
            reason = f"协力演出失败：{type(exc).__name__}: {exc}"
            record_failure_reason(reason)
            safe_traceback()
            print(f"[任务][协力演出][流程][ERROR] {reason}", flush=True)
            return False


@AgentServer.custom_action("CooperativeLiveFinalize")
class CooperativeLiveFinalize(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        try:
            if context.tasker.stopping:
                return True
            if should_stay_in_room(current_cooperative_settings()):
                print(
                    "CooperativeLive finalize=stay current_room=true",
                    flush=True,
                )
                return True
            if not CommonRecover().run(context, argv):
                print("CooperativeLive finalize_warning=演出已完成，主页恢复失败不终止任务", flush=True)
            return True
        except Exception as exc:
            if context.tasker.stopping:
                return True
            reason = f"协力演出结束导航失败：{type(exc).__name__}: {exc}"
            safe_traceback()
            print(f"CooperativeLive finalize_warning={reason}", flush=True)
            return True
