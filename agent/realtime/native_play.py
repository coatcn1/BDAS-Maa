"""C++ Native 演奏后端的设备编排、首拍门控与会话生命周期。"""

from __future__ import annotations

import time
import threading
import uuid
import queue
import math
import os
import json
import hashlib
from collections import deque
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import mean, median
from typing import Any, Callable

import numpy as np

from . import native_engine
from .optional_diagnostics import safe_print
from .native_minitouch import NativeMinitouchDevice
from .playfield_monitor import LANE_CENTERS, PlayfieldDetector
from .prepare_popup import CooperativePreparePopupDetector
from .native_start_evidence import shared_start_evidence_writer
from .native_feedback_ticket import (
    DEFAULT_FEEDBACK_INITIAL_STEP_MS, FeedbackTicketStream, SingleTapEligibility, validate_feedback_initial_step,
)
from .native_observation_clock import (
    ClockIdentity, JLOG_DEVICE_UNCERTAINTY_S, ObservationClockSnapshot, device_time_enclosure,
)
from .native_clock_observer import NativeClockObserver
try:
    from ..device_runtime_guard import NativeRunDeviceClaim, native_clock_trial_enabled, probe_native_boot_identity
except ImportError:
    from device_runtime_guard import NativeRunDeviceClaim, native_clock_trial_enabled, probe_native_boot_identity
from .runtime_flags import (
    native_timing_compensation_enabled,
    native_wait_jitter_trial_enabled,
    native_start_shape_trial_enabled,
)


TOUCH_Y = 590.0
PHOTOGATE_LATENCY_MS = 190.0
_STARTUP_TIMING_MIN_MS = 8.0
_STARTUP_TIMING_MAX_MS = 60.0


@dataclass(frozen=True, slots=True)
class NativePhaseStatus:
    """单请求的不可变回执，截图消费者只读缓存，不访问 owner 队列。"""

    run_id: str
    request_sequence: int = 0
    event_cursor: int = 0
    state: str = "idle"
    delta_ms: float = 0.0
    original_observed_s: float | None = None
    first_adjusted_due_s: float | None = None
    first_affected_chunk_sequence: int | None = None
    first_affected_action_token: int | None = None
    cumulative_phase_ms: float = 0.0
    terminal_reason: str | None = None
    transient_planned_s: float | None = None
    transient_actual_s: float | None = None
    transient_action_token: int | None = None
    transient_chunk_sequence: int | None = None
    owner: str = "feedback"
    owner_cumulative_phase_ms: float = 0.0
    transient_host_lower_s: float | None = None
    transient_host_upper_s: float | None = None
    transient_clock_epoch: int | None = None
    transient_clock_generation: int | None = None
    transient_clock_identity: ClockIdentity | None = None
    transient_trust_revision: int | None = None
    applied_host_s: float | None = None
    feedback_source: str | None = None


@dataclass(frozen=True, slots=True)
class NativeFeedbackInput:
    """已执行瞬态 DOWN；planned/actual 保留冻结执行域，另存设备原始时刻。"""

    run_id: str
    planned_s: float
    actual_s: float
    action_token: int
    chunk_sequence: int
    clock_uncertainty_ms: float | None
    device_actual_s: float | None = None
    device_uncertainty_s: float = JLOG_DEVICE_UNCERTAINTY_S
    host_lower_s: float | None = None
    host_upper_s: float | None = None
    observation_epoch: int | None = None
    observation_generation: int | None = None
    observation_identity: ClockIdentity | None = None
    observation_trust_revision: int | None = None


@dataclass(frozen=True, slots=True)
class NativeExecutedAction:
    action_token: int
    planned_s: float
    kind: str
    command: str
    single_tap: bool
    note_index: int | None = None
    original_due_s: float | None = None
    intentional_random_great: bool = False
    feedback_identity_trusted: bool = False
    structural_single_tap: bool = False


@dataclass(frozen=True, slots=True)
class NativeExecutionCommit:
    """仅接受完整会话回执后发布；不把宿主接收时刻冒充设备执行时刻。"""

    run_id: str
    command_cursor: int
    device_actual_s: float
    actual_execution_s: float
    received_host_s: float
    chunk_sequence: int
    action_tokens: tuple[int, ...]
    device_uncertainty_s: float = JLOG_DEVICE_UNCERTAINTY_S
    actions: tuple[NativeExecutedAction, ...] = ()
    last_release_host_upper_s: float | None = None
    device_input_start_s: float | None = None
    input_start_execution_s: float | None = None
    input_start_command_cursor: int | None = None
    device_commit_start_s: float | None = None
    input_clock_key: tuple | None = None
    input_provenance: tuple | None = None


@dataclass(frozen=True, slots=True)
class NativeMappedCommit:
    """覆盖时冻结的观察区间；过后不能用新 offset 追溯改写历史输入。"""

    execution: NativeExecutionCommit
    host_lower_s: float
    host_upper_s: float
    observation_epoch: int
    observation_generation: int
    clock_identity: ClockIdentity
    trust_revision: int
    input_start_host_lower_s: float | None = None
    input_start_host_upper_s: float | None = None

    @property
    def uncertainty_ms(self):
        return (self.host_upper_s - self.host_lower_s) * 500


@dataclass(frozen=True, slots=True)
class NativeClockRelationSample:
    """已接受 commit 的宿主接收与原映射关系，仅用于否定失信的视觉前提。"""

    run_id: str
    command_cursor: int
    actual_mapped_s: float
    received_host_s: float
    probe_uncertainty_ms: float | None


@dataclass(frozen=True, slots=True)
class NativeStartGatePolicy:
    """首音门控只区分进入阶段，不引入按模式变化的歌曲偏移。"""

    mode: str
    stable_duration_ms: float
    grace_ms: float


def resolve_native_start_gate_policy(run_mode: str | None) -> NativeStartGatePolicy:
    """协力/竞演已确认生命条出现，因此只需要更短的基线稳定窗口。"""
    normalized = str(run_mode or "realtime").strip().lower()
    if normalized in ("cooperative", "versus"):
        return NativeStartGatePolicy(
            mode="cooperative-playfield-confirmed",
            stable_duration_ms=120.0,
            grace_ms=500.0,
        )
    return NativeStartGatePolicy(
        mode="single-playfield-first-note",
        stable_duration_ms=250.0,
        grace_ms=500.0,
    )


class NativeStaleStartCaptureError(RuntimeError):
    """协力首音截图迟到，无法安全发布已经逾期的首批输入。"""


@dataclass(slots=True)
class _ExpectedCommand:
    """一条已发布命令及其可选高层动作回执。"""

    command: str
    chunk_sequence: int
    receipts: tuple[dict[str, object], ...] = ()
    last_in_chunk: bool = False
    used_offsets: Any | None = None
    publication_clock_key: tuple | None = None
    publication_provenance: tuple | None = None


class _ExecutionTimingTrace:
    """只记录设备执行证据，不参与调度或补偿。"""

    def __init__(self) -> None:
        self._samples: list[tuple] = []
        self._chunks: list[tuple] = []
        self._chunk_start = 0

    def observe(
        self, token: int, chunk: int, anchor_s: float,
        planned_s: float, actual_s: float, received_s: float,
    ) -> None:
        # 使用谱面计划时间作为横轴；回读线程或 owner 延迟不能改变漂移走势。
        # 元组发布后不再修改，report 只复制列表，不在演奏期间逐条写盘。
        self._samples.append((
            token, chunk, planned_s - anchor_s, planned_s, actual_s,
            (actual_s - planned_s) * 1000.0, received_s,
        ))

    def complete_chunk(self, sequence: int) -> None:
        samples = self._samples[self._chunk_start:]
        self._chunks.append((
            sequence, len(samples),
            samples[0][2] if samples else None,
            samples[-1][2] if samples else None,
            median(row[5] for row in samples) if samples else None,
        ))
        self._chunk_start = len(self._samples)

    def report(self) -> dict[str, object]:
        # 单 owner 追加不可变行；先快照完整 chunk，再快照样本，保证每个
        # 已发布 chunk 的样本都在报告中。末尾未完成 chunk 的回执仍保留。
        chunks = list(self._chunks)
        samples = list(self._samples)
        return {
            "schema_version": 1,
            "sign_convention": "positive-late-negative-early",
            "elapsed_basis": "planned-minus-first-action-anchor",
            "sample_columns": [
                "action_token", "chunk_sequence", "elapsed_s",
                "planned_engine_s", "actual_engine_s", "signed_drift_ms",
                "received_engine_s",
            ],
            "chunk_columns": [
                "chunk_sequence", "sample_count", "elapsed_start_s",
                "elapsed_end_s", "median_signed_drift_ms",
            ],
            "sample_count": len(samples),
            "samples": samples,
            "chunks": chunks,
        }


class _WaitCostEstimator:
    """只预测未来等待的常态成本，真实卡顿欠账仍由原始校准器计入。"""

    def __init__(self) -> None:
        self._samples: deque[float] = deque(maxlen=64)
        self._estimated_ms = 0.0
        self._clipped_count = 0
        self._raw_chunk_wait_ms: float | None = None

    def observe(self, event: dict[str, object]) -> None:
        command = str(event["command"])
        if command.startswith("w "):
            self._samples.append(
                float(event["cost_ms"]) - float(command.split()[1])
            )

    def estimate(
        self, fallback: float, *, raw_chunk_wait_ms: float | None = None,
    ) -> float:
        self._raw_chunk_wait_ms = raw_chunk_wait_ms
        self._clipped_count = 0
        if len(self._samples) < 8:
            self._estimated_ms = float(fallback)
            return self._estimated_ms
        samples = list(self._samples)
        center = median(samples)
        # 稀疏块的一次调度卡顿不能变成密集块每条 w 的成本。保留有界的
        # 常态波动；持续变慢会更新整个窗口，而不是被永久当作异常丢弃。
        spread = max(1.0, 6.0 * median(abs(value - center) for value in samples))
        bounded = [min(center + spread, max(center - spread, value)) for value in samples]
        self._clipped_count = sum(raw != clipped for raw, clipped in zip(samples, bounded))
        self._estimated_ms = mean(bounded)
        return self._estimated_ms

    def reset(self) -> None:
        self._samples.clear()
        self._estimated_ms = 0.0
        self._clipped_count = 0
        self._raw_chunk_wait_ms = None

    def report(self) -> dict[str, object]:
        return {
            "sample_count": len(self._samples),
            "window_samples": 64,
            "minimum_samples": 8,
            "estimated_wait_ms": self._estimated_ms,
            "raw_chunk_wait_ms": self._raw_chunk_wait_ms,
            "clipped_sample_count": self._clipped_count,
        }


class _DriftRateEstimator:
    """从有符号漂移序列估计设备时钟相对宿主的速率偏斜。

    只输出一个平滑比例 rate（正值=设备钟偏慢），交给 TouchScriptCompiler
    把宿主时间轴上的 w 按 (1 - rate) 换算成设备时间；这里不向编译器注入
    逐片残差，避免与 LatencyCalibrator 的逐命令成本校准互相叠加形成正反馈。
    """

    def __init__(
        self,
        *,
        window_s: float = 25.0,
        min_samples: int = 40,
        min_span_s: float = 8.0,
        max_rate: float = 0.010,
        dead_zone_ms_per_s: float = 0.2,
        ema_alpha: float = 0.25,
    ) -> None:
        self._window_s = max(5.0, float(window_s))
        self._min_samples = max(4, int(min_samples))
        self._min_span_s = max(1.0, float(min_span_s))
        self._max_rate = max(0.0, float(max_rate))
        self._dead_zone_ms_per_s = max(0.0, float(dead_zone_ms_per_s))
        self._ema_alpha = min(1.0, max(0.0, float(ema_alpha)))
        self._samples: deque[tuple[float, float]] = deque()
        self._rate = 0.0
        self._started = False
        self._last_slope_ms_per_s: float | None = None

    def observe(self, elapsed_s: float, signed_drift_ms: float) -> None:
        self._samples.append((float(elapsed_s), float(signed_drift_ms)))
        cutoff = self._samples[-1][0] - self._window_s
        while self._samples and self._samples[0][0] < cutoff:
            self._samples.popleft()

    def update(self) -> float:
        if len(self._samples) < self._min_samples:
            return self._rate
        xs = np.asarray([s[0] for s in self._samples], dtype=float)
        ys = np.asarray([s[1] for s in self._samples], dtype=float)
        span = float(xs[-1] - xs[0])
        if span < self._min_span_s:
            return self._rate
        # 先最小二乘、再剔除偏离最大的 20% 样本重估：对真实速率保持
        # 响应速度，同时不让偶发停顿尖峰把斜率整体拉偏。
        coefficient = np.polyfit(xs, ys, 1)
        residual = np.abs(ys - np.polyval(coefficient, xs))
        keep = residual <= np.percentile(residual, 80)
        if int(keep.sum()) >= 4:
            coefficient = np.polyfit(xs[keep], ys[keep], 1)
        slope_ms_per_s = float(coefficient[0])
        if abs(slope_ms_per_s) < self._dead_zone_ms_per_s:
            slope_ms_per_s = 0.0
        self._last_slope_ms_per_s = slope_ms_per_s
        raw_rate = float(
            np.clip(slope_ms_per_s / 1000.0, -self._max_rate, self._max_rate)
        )
        if not self._started:
            self._rate = raw_rate
            self._started = True
        else:
            self._rate += self._ema_alpha * (raw_rate - self._rate)
        self._rate = float(
            np.clip(self._rate, -self._max_rate, self._max_rate)
        )
        return self._rate

    @property
    def rate(self) -> float:
        return self._rate

    @property
    def last_slope_ms_per_s(self) -> float | None:
        return self._last_slope_ms_per_s


class NativeStartPhotogate:
    """用判定线附近的整行颜色变化定位第一颗音符。"""

    # 弹窗转场可改变整个判定带；同步双键的连接线也可能跨越多数列，
    # 因此协力/竞演须再核每列全部行，不能只凭横向宽度清除首音基线。
    _BROAD_COLUMN_MIN = 45.0
    _BROAD_COLUMN_FRACTION = 0.35

    def __init__(
        self,
        *,
        from_row: int = 510,
        to_row: int = 535,
        reference_height: int = 720,
        stable_duration_ms: float = 250.0,
        grace_ms: float = 500.0,
        change_threshold: float = 3.0,
        latency_ms: float = PHOTOGATE_LATENCY_MS,
        mode: str = "single-playfield-first-note",
        playfield_detector: Callable[[Any], bool] | None = None,
        popup_detector: Callable[[Any], bool] | None = None,
        suppress_prepare_popup: bool | None = None,
        spatial_transition_guard: bool = False,
        broad_shape_guard: bool | None = None,
    ) -> None:
        if not 0 <= from_row <= to_row < reference_height:
            raise ValueError("photogate 行范围无效")
        if stable_duration_ms < 0:
            raise ValueError("stable_duration_ms 不能为负数")
        if grace_ms < 0:
            raise ValueError("grace_ms 不能为负数")
        if change_threshold <= 0:
            raise ValueError("change_threshold 必须大于 0")
        if latency_ms < 0:
            raise ValueError("latency_ms 不能为负数")
        self._from_row = int(from_row)
        self._to_row = int(to_row)
        self._reference_height = int(reference_height)
        self._stable_duration_s = float(stable_duration_ms) / 1000.0
        self._grace_s = float(grace_ms) / 1000.0
        self._change_threshold = float(change_threshold)
        self._latency_s = float(latency_ms) / 1000.0
        if playfield_detector is None:
            self._playfield_detector = PlayfieldDetector()
        else:
            self._playfield_detector = playfield_detector
        self.mode = str(mode)
        self._spatial_transition_guard = bool(spatial_transition_guard)
        # 广域形状保护区分同步连线与整行转场；弹窗实体面板另行确认。
        self._broad_shape_guard = (
            self._spatial_transition_guard
            or self.mode.startswith(("cooperative", "versus"))
            if broad_shape_guard is None
            else bool(broad_shape_guard)
        )
        # 协力/竞演进入演奏场后可能出现“其他成员正在准备中”弹窗；其出现/消失
        # 会让整行颜色发生大变化，被首拍门控误判成第一颗音符。默认仅对
        # 协力/竞演策略启用弹窗门控，单人/校准/挑战保持原有行为。
        if suppress_prepare_popup is None:
            suppress_prepare_popup = str(mode).startswith(("cooperative", "versus"))
        self._popup_gate_enabled = bool(suppress_prepare_popup)
        self._popup_detector = (
            popup_detector
            if popup_detector is not None
            else (
                # 双 FLICK 和连接线也能围成白色轮廓，只有实心面板才清除首音基线。
                CooperativePreparePopupDetector(require_solid_panel=True)
                if self._popup_gate_enabled
                else None
            )
        )
        self._last_color: Any | None = None
        # 冻结时保存判定带逐列基线，用于区分“整行变暗/弹窗”与“窄列音符”。
        self._frozen_columns: np.ndarray | None = None
        self._frozen_band: np.ndarray | None = None
        self._frozen_frame_shape: tuple[int, int] | None = None
        self._previous_change: float | None = None
        self._previous_frame_s: float | None = None
        self._observed_since_s: float | None = None
        self.stable_since_s: float | None = None
        self.frozen_at_s: float | None = None
        self.waited_frames = 0
        self.frozen = False
        self.triggered = False
        self.last_change_score: float | None = None
        self.trigger_score: float | None = None
        self.trigger_source: str | None = None
        self.ignored_prelude_events = 0
        self.triggered_at_s: float | None = None
        self.playfield_seen_at_s: float | None = None
        self.playfield_waited_frames = 0
        self.playfield_loss_events = 0
        self._playfield_active = False
        self._prepare_popup_active = False
        self.prepare_popup_frames = 0
        self.prepare_popup_blocked_events = 0
        self._significant_events: deque[dict[str, object]] = deque(maxlen=32)
        self._diagnostic_metadata = None
        self._diagnostic_pair = deque(maxlen=2)
        self._diagnostic_warnings = deque(maxlen=2)
        self._trigger_evidence = None
    def set_frame_metadata(self, metadata):
        self._diagnostic_metadata = dict(metadata)

    def _diagnostic_observation(self, image, now):
        height = image.shape[0]
        start = max(0, min(height - 1, round(self._from_row * height / self._reference_height)))
        end = max(start, min(height - 1, round(self._to_row * height / self._reference_height)))
        roi = image[start:end + 1, :, :3].copy()
        roi.flags.writeable = False
        return roi, {**self._diagnostic_metadata, "observed_s": float(now),
            "roi": [0, start, image.shape[1], end - start + 1],
            "mean_bgr": roi.astype("float64").mean(axis=(0, 1)).tolist(),
            "reference_mean_bgr": self._last_color.tolist() if self._last_color is not None else None,
            "reference_observed_s": self._previous_frame_s,
            "previous_change": self._previous_change,
            "stable_since_s": self.stable_since_s, "frozen_at_s": self.frozen_at_s,
            "frozen": self.frozen, "grace_s": self._grace_s}

    def observe(self, image: Any, now: float) -> float | None:
        observation = None
        if self._diagnostic_metadata is not None and not self.triggered:
            try:
                observation = self._diagnostic_observation(image, now)
            except Exception as exc:
                self._diagnostic_warnings.append(type(exc).__name__)
                self._diagnostic_pair.clear()
        # 诊断异常不能改写或掩盖原门控返回值，Legacy 未开启元数据时不复制图像。
        anchor = self._observe_control(image, now)
        if observation is not None:
            try:
                roi, data = observation
                data["current_change"] = (sum(abs(a - b) for a, b in zip(data["mean_bgr"],
                    data["reference_mean_bgr"])) if data["reference_mean_bgr"] is not None else None)
                self._diagnostic_pair.append((roi, data))
                pair_matches = (len(self._diagnostic_pair) == 2
                    and self._diagnostic_pair[0][1]["observed_s"] == data["reference_observed_s"]
                    and self._diagnostic_pair[0][1]["mean_bgr"] == data["reference_mean_bgr"])
                if anchor is not None and not pair_matches:
                    self._diagnostic_warnings.append("missing-previous-roi")
                if anchor is not None and pair_matches:
                    prior_s = data["reference_observed_s"]
                    crossing_s = anchor - self._latency_s
                    self._trigger_evidence = {"observations": [item[1] for item in self._diagnostic_pair],
                        "previous_change": data["previous_change"], "current_change": data["current_change"],
                        "threshold": self._change_threshold, "crossing_s": crossing_s,
                        "crossing_fraction": ((crossing_s - prior_s) / (float(now) - prior_s)
                            if prior_s is not None and float(now) > prior_s else None),
                        "latency_ms": self._latency_s * 1000, "stable_duration_s": self._stable_duration_s,
                        "grace_s": self._grace_s, "trigger_source": self.trigger_source,
                        "warnings": list(self._diagnostic_warnings)}
            except Exception as exc:
                self._diagnostic_warnings.append(type(exc).__name__)
        return anchor

    def _reset_band_state(self) -> None:
        """演奏场尚未成立或短暂消失时，丢弃此前加载页颜色基线。"""
        self._last_color = None
        self._frozen_columns = None
        self._frozen_band = None
        self._frozen_frame_shape = None
        self._previous_change = None
        self._previous_frame_s = None
        self.stable_since_s = None
        self.frozen_at_s = None
        self.waited_frames = 0
        self.frozen = False

    def _record_event(
        self,
        event: str,
        frame_s: float,
        change_score: float,
    ) -> None:
        """只保留有界关键事件，避免逐帧日志反过来干扰实时路径。"""
        elapsed_ms = (
            (frame_s - self._observed_since_s) * 1000.0
            if self._observed_since_s is not None
            else 0.0
        )
        self._significant_events.append({
            "event": event,
            "elapsed_ms": elapsed_ms,
            "change_score": change_score,
        })

    def report(self) -> dict[str, object]:
        """输出足够复盘首音误触发或漏触发的状态。"""
        wait_ms = (
            (self.triggered_at_s - self._observed_since_s) * 1000.0
            if self.triggered_at_s is not None
            and self._observed_since_s is not None
            else None
        )
        stable_ms = (
            (self.frozen_at_s - self.stable_since_s) * 1000.0
            if self.frozen_at_s is not None and self.stable_since_s is not None
            else None
        )
        playfield_wait_ms = (
            (self.playfield_seen_at_s - self._observed_since_s) * 1000.0
            if self.playfield_seen_at_s is not None
            and self._observed_since_s is not None
            else None
        )
        return {
            "photogate_mode": self.mode,
            "photogate_playfield_evidence": "life-and-judgement-line",
            "photogate_latency_ms": self._latency_s * 1000.0,
            "photogate_wait_ms": wait_ms,
            "photogate_playfield_wait_ms": playfield_wait_ms,
            "photogate_playfield_waited_frames": self.playfield_waited_frames,
            "photogate_playfield_loss_events": self.playfield_loss_events,
            "photogate_stable_ms": stable_ms,
            "photogate_grace_ms": self._grace_s * 1000.0,
            "photogate_waited_frames": self.waited_frames,
            "photogate_ignored_prelude_events": self.ignored_prelude_events,
            "photogate_trigger_score": self.trigger_score,
            "photogate_trigger_source": self.trigger_source,
            "photogate_last_change_score": self.last_change_score,
            "photogate_prepare_popup_enabled": self._popup_gate_enabled,
            "photogate_spatial_transition_guard": self._spatial_transition_guard,
            "photogate_broad_shape_guard": self._broad_shape_guard,
            "photogate_broad_change_policy": (
                "column-mean-then-all-band-rows" if self._broad_shape_guard else "column-mean"
            ),
            "photogate_broad_pixel_change_min": self._BROAD_COLUMN_MIN,
            "photogate_broad_column_fraction": self._BROAD_COLUMN_FRACTION,
            "photogate_popup_min_panel_fill": (
                CooperativePreparePopupDetector.MIN_PANEL_FILL
                if isinstance(self._popup_detector, CooperativePreparePopupDetector)
                and self._popup_detector._require_solid_panel else None
            ),
            "photogate_prepare_popup_frames": self.prepare_popup_frames,
            "photogate_prepare_popup_blocked_events": (
                self.prepare_popup_blocked_events
            ),
            "photogate_events": list(self._significant_events),
        }

    def _observe_control(self, image: Any, now: float) -> float | None:
        """返回第一颗音符的绝对执行时刻；未触发时返回 ``None``。"""
        if self.triggered:
            return None
        if getattr(image, "ndim", 0) != 3 or image.shape[2] < 3:
            raise ValueError("photogate 需要 HxWx3 图像")
        height = int(image.shape[0])
        if height < 1:
            raise ValueError("photogate 图像高度无效")
        scale = height / self._reference_height
        from_row = max(0, min(height - 1, round(self._from_row * scale)))
        to_row = max(
            from_row,
            min(height - 1, round(self._to_row * scale)),
        )
        # 先转浮点，避免 uint8 相减在颜色下降时发生无符号回绕。
        current = image[from_row : to_row + 1, :, :3].astype("float64").mean(
            axis=(0, 1)
        )
        frame_s = float(now)
        if self._observed_since_s is None:
            self._observed_since_s = frame_s
        if not bool(self._playfield_detector(image)):
            self.playfield_waited_frames += 1
            if self._playfield_active:
                self.playfield_loss_events += 1
                self._record_event("playfield-lost", frame_s, 0.0)
            self._playfield_active = False
            self._prepare_popup_active = False
            self._reset_band_state()
            return None
        if not self._playfield_active:
            self._playfield_active = True
            self.playfield_seen_at_s = frame_s
            self._reset_band_state()
            self._record_event("playfield-visible", frame_s, 0.0)
        if self._popup_gate_enabled:
            # 弹窗存在时不允许建立颜色基线，也不允许首拍触发；弹窗消失
            # 的那一帧同样只重置基线，避免把弹窗淡出当成第一颗音符。
            if self._popup_detector is None:
                raise RuntimeError("协力弹窗门控缺少检测器")
            popup_visible = bool(self._popup_detector(image))
            if popup_visible:
                self.prepare_popup_frames += 1
                if not self._prepare_popup_active:
                    self._prepare_popup_active = True
                    self.prepare_popup_blocked_events += 1
                    self._record_event(
                        "prepare-popup-visible",
                        frame_s,
                        0.0,
                    )
                self._reset_band_state()
                return None
            if self._prepare_popup_active:
                self._prepare_popup_active = False
                self.prepare_popup_blocked_events += 1
                self._record_event("prepare-popup-gone", frame_s, 0.0)
                self._reset_band_state()
                return None
        if self._last_color is None:
            self._last_color = current
            self._previous_frame_s = frame_s
            return None
        if self._broad_shape_guard and self.frozen:
            band = image[from_row : to_row + 1, :, :3]
            if (
                self._frozen_frame_shape != image.shape[:2]
                or self._frozen_band is None
                or band.shape != self._frozen_band.shape
            ):
                # 不把另一尺寸的帧与旧冻结带插值，也不允许广播运算伪造转场证据。
                self._record_event("broad-shape-mismatch", frame_s, 0.0)
                self._reset_band_state()
                return None
        change_score = float(abs(current - self._last_color).sum())
        self.last_change_score = change_score

        if not self.frozen:
            if change_score <= self._change_threshold:
                if self.stable_since_s is None:
                    self.stable_since_s = (
                        self._previous_frame_s
                        if self._previous_frame_s is not None
                        else frame_s
                    )
                    self.waited_frames = 1
                else:
                    self.waited_frames += 1
                if frame_s - self.stable_since_s >= self._stable_duration_s:
                    self.frozen = True
                    self.frozen_at_s = frame_s
                    self._frozen_columns = image[
                        from_row : to_row + 1, :, :3
                    ].astype("float64").mean(axis=0)
                    if self._broad_shape_guard:
                        self._frozen_band = image[from_row : to_row + 1, :, :3].astype("uint8", copy=True)
                        self._frozen_frame_shape = image.shape[:2]
                    self._record_event("stable", frame_s, change_score)
            else:
                # 必须连续稳定；开场动画的任一显著变化都会重新计时。
                self._record_event("stability-reset", frame_s, change_score)
                self.stable_since_s = None
                self.waited_frames = 0
            self._previous_change = change_score
            self._previous_frame_s = frame_s
            self._last_color = current
            return None

        assert self.frozen_at_s is not None
        if frame_s - self.frozen_at_s < self._grace_s:
            if change_score >= self._change_threshold:
                self.ignored_prelude_events += 1
                self._record_event("ignored-prelude", frame_s, change_score)
            self._previous_change = change_score
            self._previous_frame_s = frame_s
            self._last_color = current
            return None

        if (
            change_score >= self._change_threshold
            and self._popup_gate_enabled
            and self._frozen_columns is not None
        ):
            # 先按原列均值筛出广域变化，再区分全高度转场和局部高度连接线。
            # 弹窗主体由前面的实心面板检测处理，与判定带形状保护分别复核。
            current_columns = image[
                from_row : to_row + 1, :, :3
            ].astype("float64").mean(axis=0)
            if self._broad_shape_guard and current_columns.shape != self._frozen_columns.shape:
                # 冻结参考不能跨分辨率复用；尺寸不一致时保守重新建立基线。
                self._record_event("broad-shape-mismatch", frame_s, change_score)
                self._reset_band_state()
                return None
            column_change = np.abs(
                current_columns - self._frozen_columns
            ).sum(axis=1)
            broad_columns = int(
                (column_change >= self._BROAD_COLUMN_MIN).sum()
            )
            broad = broad_columns >= self._BROAD_COLUMN_FRACTION * image.shape[1]
            if broad and self._broad_shape_guard:
                band = image[from_row : to_row + 1, :, :3]
                if self._frozen_band is None or band.shape != self._frozen_band.shape:
                    self._record_event("broad-shape-mismatch", frame_s, change_score)
                    self._reset_band_state()
                    return None
                # 列均值只能筛出疑似转场；连接线/双音符也会跨越多数列。
                # 仅整列所有行均显著变化才计入二维转场，先转有符号数避免回绕。
                pixels = np.abs(band.astype("int16") - self._frozen_band.astype("int16")).sum(axis=2)
                broad = int((pixels >= self._BROAD_COLUMN_MIN).all(axis=0).sum()) >= self._BROAD_COLUMN_FRACTION * image.shape[1]
            if broad:
                self._record_event(
                    "broad-change-blocked",
                    frame_s,
                    change_score,
                )
                self._reset_band_state()
                return None

        trigger_s: float | None = None
        trigger_source: str | None = None
        if (
            self._previous_change is not None
            and self._previous_change < self._change_threshold <= change_score
            and self._previous_frame_s is not None
        ):
            fraction = (self._change_threshold - self._previous_change) / max(
                change_score - self._previous_change, 1e-9
            )
            trigger_s = self._previous_frame_s + fraction * (
                frame_s - self._previous_frame_s
            )
            trigger_source = "interpolated-threshold-crossing"
        elif change_score >= self._change_threshold:
            trigger_s = frame_s
            trigger_source = "direct-threshold"

        if trigger_s is not None:
            self.triggered = True
            self.triggered_at_s = frame_s
            self.trigger_score = change_score
            self.trigger_source = trigger_source
            self._record_event("trigger", frame_s, change_score)
            self._last_color = current
            return trigger_s + self._latency_s

        self._previous_change = change_score
        self._previous_frame_s = frame_s
        self._last_color = current
        return None


class NativeMinitouchBackend:
    """显式启用后独占输入，并以 C++ PlaybackSession 滚动发布。"""

    STARTUP_PROBE_MAX_ATTEMPTS = 4
    STARTUP_PROBE_REFINE_SECONDS = .250
    STARTUP_PROBE_MIN_REMAINING_SECONDS = .050

    exclusive = True

    _clock_relation_required = True

    def __init__(
        self,
        chart_path: str | Path,
        *,
        adb_path: str,
        serial: str,
        judgement_y: float = TOUCH_Y,
        lane_centers: tuple[float, ...] = LANE_CENTERS,
        press_bias_ms: int = 0,
        max_wait_ms: int = 250,
        clock: Callable[[], float] = time.perf_counter,
        initial_offsets: dict[str, float] | None = None,
        photogate: NativeStartPhotogate | None = None,
        start_gate_mode: str = "realtime",
        device: NativeMinitouchDevice | None = None,
        session_factory: Callable[..., Any] | None = None,
        run_id: str | None = None,
        jlog_path: str | Path | None = None,
        publisher_poll_ms: float = 20.0,
        require_probe: bool | None = None,
        drift_rate_correction_enabled: bool = False,
        timing_trial_enabled: bool | None = None,
        wait_jitter_trial_enabled: bool | None = None,
        life_feedback_enabled: bool = False,
        life_feedback_initial_step_ms: int = DEFAULT_FEEDBACK_INITIAL_STEP_MS,
        observation_clock: Any | None = None,
        observation_clock_trial_enabled: bool | None = None,
        visual_refresh_enabled: bool | None = None,
        borrowed_device_lease: dict | None = None,
        random_great_options: dict | None = None,
        chart_level: int | None = None,
        expected_notes: int | None = None,
        random_great_fallback_reason: str | None = None,
        cooperative_jitter_enabled: bool = False,
    ) -> None:
        if not native_engine.available():
            raise RuntimeError(
                "Native 模块不可用："
                f"{native_engine.unavailable_reason() or 'unknown'}"
            )
        self._timeline = native_engine.compile_chart(chart_path)
        self._game_clock_chart_path = Path(chart_path)
        self._game_clock_environment = None
        self._actions: list[dict[str, object]] = list(
            self._timeline.compile_actions({})
        )
        if not self._actions:
            raise RuntimeError("谱面没有可编译的动作")
        self._run_id = run_id or str(uuid.uuid4())
        self._life_feedback_initial_step_ms = validate_feedback_initial_step(life_feedback_initial_step_ms)
        canonical_actions = self._actions
        self._simple_single_tap_feedback = bool(life_feedback_enabled)
        self._game_clock_feedback_enabled = not self._simple_single_tap_feedback
        self._random_great_feedback_enabled = False
        self._random_great_identity_enabled = False
        self._random_great_feedback_plan = None
        self._random_great_feedback_identity_chain = None
        self._random_great_feedback_disabled_reason = None
        self._random_great_report = {"enabled": False, "status": "disabled", "actual_great_measured": False}
        if random_great_fallback_reason:
            self._random_great_report.update(status="fallback", reason=random_great_fallback_reason,
                                            requested_enabled=True)
        from .native_random_great import (
            build_random_great_safety_context, chart_random_great_inputs, plan_random_great, random_great_enabled,
        )
        if random_great_enabled(random_great_options or {}, start_gate_mode):
            try:
                ordinary, total = chart_random_great_inputs(chart_path)
                if expected_notes is not None and (type(expected_notes) is not int or expected_notes <= 0 or expected_notes != total):
                    raise ValueError("整曲可见判定数与曲库 expected_notes 不一致或无效")
                planned, report = plan_random_great(self._actions, options=random_great_options,
                    mode=start_gate_mode, run_id=self._run_id, level=chart_level,
                    total_judgements=total, ordinary_single_note_indices=ordinary,
                    safety_context=build_random_great_safety_context(chart_path, self._actions,
                        lane_centers=lane_centers, judgement_y=judgement_y))
                report["denominator_source"] = "verified-chart-visible+catalog" if expected_notes is not None else "chart-visible"
                report["phase_feedback_requested"] = bool(life_feedback_enabled)
                self._random_great_feedback_enabled = bool(report['selected']) and bool(life_feedback_enabled)
                self._random_great_identity_enabled = self._random_great_feedback_enabled
                report["phase_feedback_suppressed"] = bool(report['selected']) and not self._random_great_identity_enabled
                report["phase_feedback_suppressed_reason"] = "intentional-random-great" if report["phase_feedback_suppressed"] else None
                self._actions, self._random_great_report = planned, report
                visual_refresh_enabled = False
            except Exception as exc:
                self._random_great_report = {"enabled": False, "status": "fallback", "actual_great_measured": False,
                                             "reason": f"{type(exc).__name__}: {exc}"}
                safe_print(f"NativeRandomGreat warning={type(exc).__name__}: {exc}; 保留原始输入", flush=True)
            else:
                safe_print("NativeRandomGreat " + json.dumps({key: value for key, value in report.items()
                    if key != "selected_notes"}, ensure_ascii=False), flush=True)
        if self._random_great_identity_enabled:
            try:
                from .native_random_great import build_random_great_feedback_plan
                self._random_great_feedback_plan = build_random_great_feedback_plan(
                    canonical_actions, self._actions, chart_sha256=hashlib.sha256(Path(chart_path).read_bytes()).hexdigest())
            except Exception as exc:
                self._random_great_feedback_disabled_reason = 'plan-identity:' + type(exc).__name__
        self._cooperative_jitter_report = None
        if cooperative_jitter_enabled:
            try:
                from .native_cooperative_jitter import plan_cooperative_jitter

                # GREAT 仍用完整原谱校验；漏键随后删除整组动作，避免改变判定分母。
                # 从真实动作差异取保护集合，不依赖有长度上限的诊断 selected_notes。
                protected = {before["note_index"] for before, after in zip(canonical_actions, self._actions)
                             if before != after}
                planned, jitter_report = plan_cooperative_jitter(
                    self._actions, chart_path=chart_path, run_id=self._run_id,
                    enabled=True, mode=start_gate_mode, protected_note_indices=protected)
            except Exception as exc:
                self._cooperative_jitter_report = {
                    "enabled": False, "requested_enabled": True, "status": "fallback", "selected": 0,
                    "reason": f"{type(exc).__name__}: {exc}"}
                safe_print(f"NativeCooperativeJitter warning={type(exc).__name__}: {exc}; 保留现有输入", flush=True)
            else:
                self._actions, self._cooperative_jitter_report = planned, jitter_report
                safe_print("NativeCooperativeJitter " + json.dumps(jitter_report, ensure_ascii=False), flush=True)
        self._clock = clock
        self._start_evidence_ticket = None
        self._start_evidence_warning = None
        try:
            self._start_evidence_writer = shared_start_evidence_writer()
        except Exception as exc:
            self._start_evidence_writer = None
            self._start_evidence_warning = "首音证据后台初始化失败：" + type(exc).__name__
        self._start_frame_metadata = {}
        self._config = {
            "judgement_y": float(judgement_y),
            "press_bias_ms": int(press_bias_ms),
            "max_wait_ms": int(max_wait_ms),
            "lane_centers": list(lane_centers),
        }
        self._frozen_timing_offset_ms = int(press_bias_ms)
        self._frozen_offsets = dict(initial_offsets or {})
        self._compiler = native_engine.touch_script_compiler(
            offsets=self._frozen_offsets
        )
        self._timing_trial_enabled = (
            native_timing_compensation_enabled()
            if timing_trial_enabled is None
            else bool(timing_trial_enabled)
        )
        trial_setter = getattr(
            self._compiler, "set_wait_cost_recovery_enabled", None
        )
        if self._timing_trial_enabled:
            if not callable(trial_setter):
                raise RuntimeError("Native 模块缺少等待成本补偿接口")
            trial_setter(True)
        self._receipt_reader = getattr(
            self._compiler, "execution_receipts", None
        )
        if self._receipt_reader is None:
            self._receipt_reader = getattr(
                self._compiler, "last_execution_receipts", None
            )
        if self._receipt_reader is None:
            raise RuntimeError("Native 模块缺少动作执行回执接口")
        self._calibrator = native_engine.latency_calibrator()
        self._wait_cost_estimator = (
            _WaitCostEstimator()
            if (
                False
                if wait_jitter_trial_enabled is None
                else bool(wait_jitter_trial_enabled)
            ) else None
        )
        if native_wait_jitter_trial_enabled():
            print("NativeMinitouch MAABANGDREAM_NATIVE_WAIT_JITTER_TRIAL 已弃用；以演出设置为准", flush=True)
        # 旁路观察源是内部注入 seam；尚未接入消费者时不改变 C5 生产门禁。
        self._observation_clock = observation_clock
        self._native_clock_trial = (native_clock_trial_enabled() if observation_clock_trial_enabled is None
                                    else bool(observation_clock_trial_enabled))
        # 预武装与正式消费共享一次选择；保留显式 False 和旧环境试验兼容，
        # 后续采样器不得因进程环境变化切换当前局的反馈模型。
        self._native_visual_refresh_enabled = not self._simple_single_tap_feedback and (
            os.environ.get("MAABANGDREAM_NATIVE_VISUAL_REFRESH_TRIAL") == "1"
            if visual_refresh_enabled is None else bool(visual_refresh_enabled)
        )
        self._native_observer_cleanup_allowed = threading.Event() if self._native_clock_trial else None
        self._native_input_stop_requested = threading.Event()
        self._native_stop_lifecycle_lock = threading.Lock()
        self._native_stop_started = False
        self._native_adb_path, self._native_serial = adb_path, serial
        self._borrowed_device_lease = borrowed_device_lease
        self._native_device_claim = None
        self._native_startup_rollback_status = None
        self._native_ownership_setup_done = threading.Event()
        self._native_ownership_setup_done.set()
        self._native_ownership_cleanup_done = threading.Event()
        self._native_ownership_finisher = None
        self._native_ownership_warning = None
        if not self._native_clock_trial:
            self._native_ownership_setup_done.set()
            self._native_ownership_cleanup_done.set()
        self._observation_clock_reader_failed = False
        self._execution_commits: tuple[NativeExecutionCommit, ...] = ()
        self._geometry_input_proof_disabled_reason = None
        self._observed_touch_transaction = None
        self._mapped_execution_commits: tuple[NativeMappedCommit, ...] = ()
        self._observation_mapping_disabled_reason = None
        self._observation_refresh_key = None
        self._observation_refresh_epoch = None
        self._observation_pending_attempts = {}
        self._observation_rejected_cursors = set()
        self._feedback_release_host_upper_s = None
        self._observation_last_snapshot = None
        self._observation_reader_lost = False
        self._observation_reader_fence = None
        self._observation_trust_revision = 0
        self._observation_hard_revision = 0
        self._observation_hard_lost = False
        self._observation_local_recovery = None
        self._observation_pinned_identity = None
        self._observation_effective_key = None
        self._observation_effective_snapshot = None
        self._observation_validated_snapshot = None
        self._observation_ever_ready = False
        self._execution_commit_disabled_reason = None
        self._jlog_path = Path(jlog_path) if jlog_path is not None else None
        # 速率估计按 chunk 聚合：设备回执成簇到达（同一 commit 的动作共享
        # 实际时刻），逐条回执喂回归会在窗口内得到大幅摆动的斜率甚至符号
        # 翻转；先按 chunk 取中位数再估计，才是稳定的设备钟速率偏斜。
        self._chunk_drift_points: dict[int, list[tuple[float, float]]] = {}
        self._drift_rate_max_rate = 0.010
        self._device = device or NativeMinitouchDevice(
            adb_path,
            serial,
            jlog_path=self._jlog_path,
        )
        self._device_start_cancel = threading.Event()
        self._device_start_commit_lock = threading.Lock()
        self._device_cleanup_lock = threading.Lock()
        self._require_probe = (
            device is None if require_probe is None else bool(require_probe)
        )
        normalized_start_mode = str(start_gate_mode or "realtime").strip().lower()
        start_policy = resolve_native_start_gate_policy(start_gate_mode)
        self._stale_start_capture_guard_enabled = (
            normalized_start_mode == "cooperative"
            and os.environ.get("MAABANGDREAM_NATIVE_STALE_START_GUARD") == "1"
        )
        self._photogate = photogate or NativeStartPhotogate(
            stable_duration_ms=start_policy.stable_duration_ms,
            grace_ms=start_policy.grace_ms,
            mode=start_policy.mode,
            spatial_transition_guard=(
                normalized_start_mode in ("cooperative", "versus")
                and native_start_shape_trial_enabled()
            ),
        )
        self._session_factory = session_factory or native_engine.playback_session
        self._session = self._session_factory(
            publish=self._publish_chunk,
            request_reset=self._device.request_reset,
            # reset 执行证据由 Python owner 从设备 jlog 回传；C++ 超时不能先行
            # close/kill，否则会在排队的 r 真正执行前截断唯一释放命令。
            fallback_stop=lambda: False,
            clock=self._clock,
            config={
                "lookahead_s": 0.500,
                "low_water_s": 0.200,
                "max_queue_s": 0.750,
                "reset_timeout_s": 1.000,
                "cancel_deadline_s": 1.000,
            },
        )
        self.life_feedback_enabled = bool(life_feedback_enabled)
        self._feedback_tickets = None
        self._feedback_single_taps = None
        self._feedback_ticket_disabled_reason = None
        if self.life_feedback_enabled:
            try:
                self._feedback_tickets = FeedbackTicketStream(self._run_id,
                    random_great_feedback_guard_enabled=(
                        self._random_great_identity_enabled and self._simple_single_tap_feedback))
                self._feedback_single_taps = SingleTapEligibility(self._actions, allow_groups=False)
                if self._random_great_identity_enabled and self._random_great_feedback_plan is not None:
                    from .native_feedback_ticket import FeedbackReceiptIdentityChain
                    self._random_great_feedback_identity_chain = FeedbackReceiptIdentityChain(
                        self._random_great_feedback_plan, self._actions)
            except Exception as exc:
                self._feedback_ticket_disabled_reason = f"init:{type(exc).__name__}: {exc}"
        if self.life_feedback_enabled and not all(callable(method) for method in (
            getattr(self._session, "apply_future_phase", None),
            getattr(self._compiler, "phase_boundary_safe", None),
            getattr(self._compiler, "contact_available_s", None),
        )):
            raise RuntimeError("Native 模块缺少掉血反馈安全相位接口，请重新构建 Native")
        if self._native_clock_trial and not (
            callable(getattr(self._compiler, 'pending_up_boundary_s', None))
            and callable(getattr(self._session, 'supports_window_end_cap', None))
            and self._session.supports_window_end_cap()
        ):
            raise RuntimeError("Native 模块缺少试验相位窗口裁限接口，请重新构建 Native")
        # 主截图消费者只提交空闲单槽；唯一 owner 才能验证并移动未来切片。
        self._phase_lock = threading.Lock()
        self._phase_closed = False
        self._visual_phase_guard = False
        self._visual_phase_guard_requested = False
        self._visual_phase_guard_epoch = 0
        self._phase_owner_totals = {"feedback": 0.0, "game-clock": 0.0}
        self._phase_slot: tuple[str, int, float, float, float] | None = None
        self._phase_sequence = 0
        self._phase_invalidated_sequence = 0
        self._phase_applied_pending = None
        self._phase_events: deque[dict[str, object]] = deque(maxlen=128)
        self._phase_receipts: deque[tuple[int, float, float, float, float, float | None]] = deque(maxlen=64)
        # 每项是一份 commit，不能用截图频率或分块数推断回执数量。
        self._phase_receipt_diagnostics = deque(maxlen=128)
        self._phase_receipts_dropped = 0
        self._clock_relation_samples: tuple[NativeClockRelationSample, ...] = ()
        self._clock_relation_disabled_reason = None
        self._phase_receipt_diagnostics_dropped = 0
        self._feedback_input_history_dropped = 0
        self._feedback_input_history: tuple[NativeFeedbackInput, ...] = ()
        self._feedback_input_snapshot = (float("-inf"), float("-inf"))
        self._feedback_transient_snapshot = (None, None, None, None)
        self._phase_status = NativePhaseStatus(self._run_id)
        self._phase_last_applied_status = None
        self._phase_applied_history = ()
        self._phase_applied_history_disabled_reason = None
        self._state = "idle"
        self._first_read_delay_s = 0.004
        self._first_action_anchor_s: float | None = None
        self._start_last_sequence: int | None = None
        self._log_cursor = 0
        self._probe_published_at: float | None = None
        self._probe_expected: deque[str] = deque()
        self._probe_complete = threading.Event()
        self._startup_probe_refinement_enabled = bool(self._native_clock_trial and self.life_feedback_enabled and self._require_probe)
        self._startup_probe_lock = threading.RLock()
        self._startup_probe_active = None
        self._startup_probe_samples = ()
        self._startup_probe_frozen = False
        self._startup_probe_selection = None
        self._startup_probe_reason = 'pending' if self._startup_probe_refinement_enabled else 'disabled'
        self._playback_observation_started = False
        self._observation_cancelled = False
        self._cancelled_probe_snapshot = None
        self._cancelled_prestart_logs = None
        self._startup_probe_source_generation = None
        self._expected_commands: deque[_ExpectedCommand] = deque()
        self._published_commands = 0
        self._observed_commands = 0
        self._published_action_tokens: set[int] = set()
        self._observed_action_tokens: set[int] = set()
        self._device_clock_offset_s: float | None = None
        self._clock_uncertainty_ms: float | None = None
        self._clock_basis = "unavailable"
        self._last_device_start_ms: float | None = None
        self._last_device_end_ms: float | None = None
        self._observation_error: str | None = None
        self._observation_complete = threading.Event()
        self._calibration_chunks = 0
        self._calibration_correction_ms = 0.0
        self._chunk_timing_lock = threading.Lock()
        self._chunk_timing: deque[dict[str, object]] = deque(maxlen=4096)
        self._chunk_timing_total = 0
        self._execution_timing = _ExecutionTimingTrace()
        self._first_chunk_pipeline_lock = threading.Lock()
        self._first_chunk_pipeline = self._new_first_chunk_pipeline()
        self._startup_timing_trial_lock = threading.Lock()
        self._startup_timing_trial = {
            "enabled": self._timing_trial_enabled,
            "observed_delay_ms": None,
            "correction_ms": 0.0,
            "reason": "pending" if self._timing_trial_enabled else "disabled",
        }
        self._startup_timing_trial_attempted = False
        self._drift_rate_estimator = (
            _DriftRateEstimator() if drift_rate_correction_enabled else None
        )
        self._drift_rate_estimate = 0.0
        self._last_observed_offsets = dict(self._frozen_offsets)
        self._final_window_end_s: float | None = None
        self._game_terminal_reason: str | None = None
        self._cancelled_pending_commands = 0
        self._cancelled_pending_actions = 0
        self._release_latency_ms: float | None = None
        self._release_confirmed: bool | None = None
        self._release_error: str | None = None
        self._release_diagnostics: dict[str, object] = {
            "reset_requested": False,
            "reset_sent": False,
            "reset_executed": False,
            "reset_execution_latency_ms": None,
            "release_proof": None,
            "forced_kill_used": False,
            "release_sequence_confirmed": False,
            "release_contacts": [],
            "release_scope": "minitouch-protocol-and-cleanup",
        }
        self._cleanup_warning: str | None = None
        self._publish_error: str | None = None
        self._device_thread: threading.Thread | None = None
        self._device_error: str | None = None
        self._publisher_thread: threading.Thread | None = None
        self._publisher_error: str | None = None
        self._publisher_poll_s = max(0.005, float(publisher_poll_ms) / 1000.0)
        self._owner_commands: queue.Queue[
            tuple[str, tuple[object, ...], queue.Queue[object]]
        ] = queue.Queue()
        self._session_state = "idle"
        self._session_report: dict[str, object] = {}
        self._session_terminal = threading.Event()
        self._final_chunk_published = False

    @property
    def active(self) -> bool:
        return self._state == "running"

    @property
    def takeover(self) -> bool:
        """后端一旦被选择就独占，触发失败也不得切回 Legacy。"""
        return True

    @property
    def finished(self) -> bool:
        return self._state in {"finished", "cancelled", "failed"}

    @property
    def first_action_anchor_s(self) -> float | None:
        return self._first_action_anchor_s

    @property
    def first_read_delay_ms(self) -> float:
        return self._first_read_delay_s * 1000.0

    @property
    def observed_offsets(self) -> dict[str, float]:
        """返回最近一个完整已执行切片的设备延迟观测。"""
        if int(getattr(self._calibrator, "event_count", 0)) <= 0:
            return dict(self._last_observed_offsets)
        return self._offsets_to_dict(self._calibrator.offsets)

    @staticmethod
    def _offsets_to_dict(offsets: Any) -> dict[str, float]:
        return {
            "down_ms": float(getattr(offsets, "down_ms", 0.0)),
            "up_ms": float(getattr(offsets, "up_ms", 0.0)),
            "move_ms": float(getattr(offsets, "move_ms", 0.0)),
            "wait_ms": float(getattr(offsets, "wait_ms", 0.0)),
            "interval_ms": float(getattr(offsets, "interval_ms", 0.0)),
        }

    def _execution_receipts(self) -> list[dict[str, object]]:
        value = (
            self._receipt_reader()
            if callable(self._receipt_reader)
            else self._receipt_reader
        )
        return [dict(item) for item in list(value)]

    @staticmethod
    def _new_first_chunk_pipeline() -> dict[str, object]:
        """创建固定字段的首切片诊断；未观测边界必须保留为 null。"""
        return {
            "schema_version": 1,
            "scope": "first-playback-chunk-only",
            "host_clock_domain": "host-perf-counter-seconds",
            "device_clock_domain": "minitouch-CLOCK_REALTIME-milliseconds",
            "duration_sign_convention": (
                "positive=later-boundary-minus-earlier-boundary"
            ),
            "sequence": None,
            "session_current_s": None,
            "window_start_s": None,
            "callback_entry_s": None,
            "compile_start_s": None,
            "compile_end_s": None,
            "mapping_end_s": None,
            "receipt_end_s": None,
            "records_end_s": None,
            "payload_end_s": None,
            "socket_send_begin_s": None,
            "socket_send_end_s": None,
            "payload_bytes": None,
            "send_calls": None,
            "sent_bytes": None,
            "send_success": None,
            "first_jlog_command": None,
            "first_jlog_start_device_ms": None,
            "first_jlog_end_device_ms": None,
            "first_jlog_received_s": None,
            "first_jlog_start_engine_s": None,
            "first_jlog_end_engine_s": None,
            "first_wait_jlog_command": None,
            "first_wait_requested_ms": None,
            "first_wait_start_device_ms": None,
            "first_wait_end_device_ms": None,
            "first_wait_received_s": None,
            "clock_mapping_basis": None,
        }

    @staticmethod
    def _finite_or_none(value: object) -> float | None:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if math.isfinite(number) else None

    @staticmethod
    def _int_or_none(value: object) -> int | None:
        try:
            return int(value)
        except (TypeError, ValueError, OverflowError):
            return None

    def _diagnostic_clock_s(self) -> float | None:
        """诊断读时钟失败不能改变发布、取消或释放结果。"""
        try:
            value = float(self._clock())
        except Exception:  # noqa: BLE001 - 诊断必须旁路失败
            return None
        return value if math.isfinite(value) else None

    def _begin_first_chunk_pipeline(
        self, chunk: dict[str, object], callback_entry_s: float | None
    ) -> bool:
        sequence = int(chunk["sequence"])
        with self._first_chunk_pipeline_lock:
            if self._first_chunk_pipeline["sequence"] is not None:
                return False
            self._first_chunk_pipeline.update({
                "sequence": sequence,
                "session_current_s": self._finite_or_none(
                    chunk.get("session_current_s")
                ),
                "window_start_s": self._finite_or_none(
                    chunk.get("window_start_s")
                ),
                "callback_entry_s": callback_entry_s,
            })
        return True

    def _update_first_chunk_pipeline(
        self, sequence: int, **fields: object
    ) -> None:
        with self._first_chunk_pipeline_lock:
            if self._first_chunk_pipeline["sequence"] != int(sequence):
                return
            self._first_chunk_pipeline.update(fields)

    def _first_chunk_pipeline_report(self) -> dict[str, object]:
        lock = getattr(self, "_first_chunk_pipeline_lock", None)
        pipeline = getattr(self, "_first_chunk_pipeline", None)
        if lock is None or pipeline is None:
            result = self._new_first_chunk_pipeline()
        else:
            with lock:
                result = dict(pipeline)

        def elapsed_ms(later: str, earlier: str) -> float | None:
            later_value = self._finite_or_none(result.get(later))
            earlier_value = self._finite_or_none(result.get(earlier))
            if later_value is None or earlier_value is None:
                return None
            return (later_value - earlier_value) * 1000.0

        raw_start = self._finite_or_none(
            result.get("first_jlog_start_device_ms")
        )
        raw_end = self._finite_or_none(
            result.get("first_jlog_end_device_ms")
        )
        wait_start = self._finite_or_none(
            result.get("first_wait_start_device_ms")
        )
        wait_end = self._finite_or_none(
            result.get("first_wait_end_device_ms")
        )
        wait_requested = self._finite_or_none(
            result.get("first_wait_requested_ms")
        )
        wait_actual = (
            wait_end - wait_start
            if wait_start is not None and wait_end is not None
            else None
        )
        result["durations_ms"] = {
            "session_current_to_callback_entry": elapsed_ms(
                "callback_entry_s", "session_current_s"
            ),
            "host_build": elapsed_ms("payload_end_s", "callback_entry_s"),
            "socket_send": elapsed_ms(
                "socket_send_end_s", "socket_send_begin_s"
            ),
            "socket_send_end_to_first_jlog_start": elapsed_ms(
                "first_jlog_start_engine_s", "socket_send_end_s"
            ),
            "first_jlog_start_to_end": (
                raw_end - raw_start
                if raw_start is not None and raw_end is not None
                else None
            ),
            "first_wait_actual": wait_actual,
            "first_wait_error": (
                wait_actual - wait_requested
                if wait_actual is not None and wait_requested is not None
                else None
            ),
        }
        return result

    def _startup_timing_trial_report(self) -> dict[str, object]:
        lock = getattr(self, "_startup_timing_trial_lock", None)
        state = getattr(self, "_startup_timing_trial", None)
        if lock is None or not isinstance(state, dict):
            return {
                "enabled": False,
                "observed_delay_ms": None,
                "correction_ms": 0.0,
                "reason": "unavailable",
            }
        with lock:
            return dict(state)

    def _compiler_timing_trial_report(self) -> dict[str, object]:
        result = {
            "wait_cost_recovery_enabled": bool(
                getattr(self, "_timing_trial_enabled", False)
            ),
            "residual_ms": None,
            "positive_recovered_ms": 0.0,
            "positive_recovery_waits": 0,
            "positive_budget_exhausted": 0,
            "positive_no_wait_available": 0,
        }
        compiler = getattr(self, "_compiler", None)
        reader = getattr(compiler, "timing_trial_report", None)
        if not callable(reader):
            return result
        try:
            values = dict(reader())
        except (TypeError, ValueError):
            return result
        result.update(values)
        return result

    def _maybe_apply_startup_timing_trial(
        self,
        mapped_start_s: float | None,
        window_start_s: float | None,
    ) -> None:
        """只回收首条设备命令前的启动开销，后续漂移仍由既有门禁观察。"""
        lock = getattr(self, "_startup_timing_trial_lock", None)
        state = getattr(self, "_startup_timing_trial", None)
        if lock is None or not isinstance(state, dict):
            return
        with lock:
            if self._startup_timing_trial_attempted:
                return
            self._startup_timing_trial_attempted = True
            if not self._timing_trial_enabled:
                self._startup_timing_trial["reason"] = "disabled"
                return
            if self._clock_basis != "probe-midpoint":
                self._startup_timing_trial["reason"] = "clock-basis-not-probe-midpoint"
                return
            try:
                clock_uncertainty_ms = float(self._clock_uncertainty_ms)
            except (TypeError, ValueError):
                clock_uncertainty_ms = float("nan")
            if (
                not math.isfinite(clock_uncertainty_ms)
                or clock_uncertainty_ms < 0.0
                or clock_uncertainty_ms > 1.0
            ):
                self._startup_timing_trial["reason"] = "clock-uncertainty-over-1ms"
                return
            try:
                mapped_start = float(mapped_start_s)
                window_start = float(window_start_s)
            except (TypeError, ValueError):
                mapped_start = float("nan")
                window_start = float("nan")
            if not math.isfinite(mapped_start) or not math.isfinite(window_start):
                self._startup_timing_trial["reason"] = "missing-first-window-mapping"
                return
            delay_ms = (mapped_start - window_start) * 1000.0
            self._startup_timing_trial["observed_delay_ms"] = delay_ms
            if delay_ms < _STARTUP_TIMING_MIN_MS:
                self._startup_timing_trial["reason"] = "delay-below-8ms"
                return
            if delay_ms > _STARTUP_TIMING_MAX_MS:
                self._startup_timing_trial["reason"] = "delay-over-60ms"
                return
            self._compiler.add_residual_ms(delay_ms)
            self._startup_timing_trial["correction_ms"] = delay_ms
            self._startup_timing_trial["reason"] = "applied"

    def _fail_observation(self, reason: str) -> None:
        if getattr(self, "_observation_cancelled", False) and self._observation_error is not None:
            reason = self._observation_error
        else:
            self._observation_error = reason
        raise RuntimeError(f"Native jlog 执行证据无效：{reason}")

    def _record_chunk_timing(self, values: dict[str, object]) -> None:
        # 唯一 owner 只更新有界内存证据；报告线程读取副本，不做热路径落盘。
        lock = getattr(self, "_chunk_timing_lock", None)
        if lock is not None:
            with lock:
                self._chunk_timing.append(values)
                self._chunk_timing_total += 1

    def _chunk_timing_report(self) -> dict[str, object]:
        lock = getattr(self, "_chunk_timing_lock", None)
        if lock is None:
            return {"records": [], "dropped_records": 0}
        with lock:
            return {"records": list(self._chunk_timing),
                    "dropped_records": self._chunk_timing_total - len(self._chunk_timing)}

    def _complete_observed_chunk(self, expected: _ExpectedCommand) -> None:
        """只用完整执行完的切片校准尚未编译的未来切片。"""
        if expected.used_offsets is None:
            self._fail_observation(
                f"chunk={expected.chunk_sequence} 缺少编译时 offset 快照"
            )
        if int(getattr(self._calibrator, "event_count", 0)) <= 0:
            self._fail_observation(
                f"chunk={expected.chunk_sequence} 没有可校准的命令"
            )
        correction_ms = float(
            self._calibrator.correction_ms(expected.used_offsets)
        )
        offsets = self._calibrator.offsets
        raw_offsets = self._offsets_to_dict(offsets)
        residual_before = self._compiler_timing_trial_report()["residual_ms"]
        sample_counts_value = getattr(
            self._calibrator, "sample_counts", None
        )
        if callable(sample_counts_value):
            sample_counts_value = sample_counts_value()
        sample_counts = dict(sample_counts_value or {})
        for sample_key, offset_field in {
            "down": "down_ms",
            "up": "up_ms",
            "move": "move_ms",
            "wait": "wait_ms",
            "interval": "interval_ms",
        }.items():
            if int(sample_counts.get(sample_key, 1)) <= 0:
                setattr(
                    offsets,
                    offset_field,
                    float(getattr(expected.used_offsets, offset_field)),
                )
        wait_estimator = getattr(self, "_wait_cost_estimator", None)
        if wait_estimator is not None and int(sample_counts.get("wait", 1)) > 0:
            offsets.wait_ms = wait_estimator.estimate(
                float(expected.used_offsets.wait_ms),
                raw_chunk_wait_ms=float(offsets.wait_ms),
            )
        # correction_ms 已用未过滤的实际成本计算：只替换未来预测，不能
        # 擦掉这次真实卡顿，也不能修改已发布切片或本局 Profile 偏移。
        self._compiler.add_residual_ms(correction_ms)
        self._compiler.set_offsets(offsets)
        self._last_observed_offsets = self._offsets_to_dict(offsets)
        self._record_chunk_timing({
            "event": "calibration", "sequence": int(expected.chunk_sequence),
            "observed_s": self._diagnostic_clock_s(),
            "used_offsets": self._offsets_to_dict(expected.used_offsets),
            "raw_offsets": raw_offsets, "filtered_offsets": dict(self._last_observed_offsets),
            "correction_ms": correction_ms, "sample_counts": sample_counts,
            "residual_before_ms": residual_before,
            "residual_after_ms": self._compiler_timing_trial_report()["residual_ms"],
        })
        self._calibration_correction_ms += correction_ms
        self._calibration_chunks += 1
        self._calibrator.reset()
        reset_session = getattr(self._session, "reset_calibration", None)
        if reset_session is not None:
            reset_session()
        if self._drift_rate_estimator is not None:
            points = self._chunk_drift_points.pop(
                int(expected.chunk_sequence), []
            )
            if points:
                self._drift_rate_estimator.observe(
                    median(point[0] for point in points),
                    median(point[1] for point in points),
                )
            measured = self._drift_rate_estimator.update()
            # 估计器看到的是“已经施加校正后”的残差斜率；把当前已施加的
            # 速率加回才是设备钟的真实偏斜。只按残差设置校正会让闭环只
            # 抵消一半（残差 = 真实速率 - 已施加速率，固定点为真值的一半）。
            self._drift_rate_estimate = float(
                np.clip(
                    measured + self._drift_rate_estimate,
                    -self._drift_rate_max_rate,
                    self._drift_rate_max_rate,
                )
            )
            self._compiler.set_rate_correction(self._drift_rate_estimate)
        self._execution_timing.complete_chunk(expected.chunk_sequence)

    def _observe_new_logs(self) -> None:
        try:
            timestamped_reader = getattr(
                self._device, "log_records_since", None
            )
            if timestamped_reader is not None:
                cursor, records = timestamped_reader(self._log_cursor)
            else:
                cursor, lines = self._device.logs_since(self._log_cursor)
                records = [(line, self._clock()) for line in lines]
        except Exception as exc:  # noqa: BLE001 - 游标丢失必须终止 Native
            if not (getattr(self, "_observation_cancelled", False) and self._observation_error is not None):
                self._observation_error = f"读取 jlog 失败：{type(exc).__name__}: {exc}"
            raise
        self._log_cursor = cursor
        for raw_cursor, (line, received_s) in enumerate(records, cursor - len(records) + 1):
            if not line.startswith("jlog "):
                continue
            event = native_engine.parse_minitouch_log(line)
            if event is None:
                if self._playback_observation_started or getattr(self, "_observation_cancelled", False):
                    self._fail_observation("无法解析设备返回的 jlog 行")
                continue
            start_ms = float(event["start_ms"])
            end_ms = float(event["end_ms"])
            cost_ms = float(event["cost_ms"])
            if not all(math.isfinite(value) for value in (start_ms, end_ms, cost_ms)):
                self._fail_observation("jlog 含有非有限时间值")
            if end_ms < start_ms or cost_ms < 0.0:
                self._fail_observation(
                    "jlog 时间范围无效："
                    f"start={start_ms} end={end_ms} cost={cost_ms}"
                )
            if (
                self._last_device_start_ms is not None
                and start_ms < self._last_device_start_ms
            ):
                self._fail_observation(
                    "设备 jlog 时钟倒退："
                    f"previous={self._last_device_start_ms} current={start_ms}"
                )
            if (
                self._last_device_end_ms is not None
                and start_ms + 1e-6 < self._last_device_end_ms
            ):
                self._fail_observation(
                    "设备 jlog 命令发生重叠："
                    f"previous_end={self._last_device_end_ms} "
                    f"current_start={start_ms}"
                )
            self._last_device_start_ms = start_ms
            self._last_device_end_ms = end_ms
            command = str(event["command"]).strip()
            if not command:
                self._fail_observation("jlog 命令为空")
            if self._observation_cancelled and not self._playback_observation_started:
                if type(received_s) not in (int, float) or not math.isfinite(received_s):
                    self._fail_observation("取消期 jlog 宿主接收时间不可信")
                self._observe_cancelled_prestart(command, received_s, raw_cursor, timestamped_reader)
                continue
            if not self._playback_observation_started:
                if getattr(self, '_startup_probe_refinement_enabled', False):
                    self._observe_startup_probe(command, start_ms, end_ms, received_s, raw_cursor)
                    continue
                if not self._probe_expected:
                    continue
                expected_probe = self._probe_expected[0]
                if command != expected_probe:
                    self._fail_observation(
                        "启动探测命令失配："
                        f"expected={expected_probe!r} actual={command!r}"
                    )
                self._probe_expected.popleft()
                if command.startswith("w "):
                    nominal = float(command.split()[1])
                    if nominal <= 1 and self._probe_published_at is not None:
                        # 以日志接收线程的宿主 perf_counter 截断 owner 轮询抖动；
                        # 用 NTP midpoint 近似映射设备 CLOCK_REALTIME，并记录探测误差上界。
                        round_trip = max(
                            0.0,
                            float(received_s) - self._probe_published_at,
                        )
                        midpoint_s = self._probe_published_at + round_trip / 2
                        device_start_s = start_ms / 1000.0
                        self._device_clock_offset_s = (
                            midpoint_s - device_start_s
                        )
                        self._clock_uncertainty_ms = round_trip * 500.0
                        self._clock_basis = "probe-midpoint"
                        estimate = min(0.015, max(0.001, round_trip / 2))
                        self._first_read_delay_s = estimate
                        self._probe_published_at = None
                if not self._probe_expected:
                    self._probe_complete.set()
                continue
            if self._observation_cancelled:
                continue
            if not self._expected_commands:
                self._fail_observation(
                    f"收到未发布的设备命令 actual={command!r}"
                )
            expected = self._expected_commands[0]
            pipeline_lock = getattr(self, "_first_chunk_pipeline_lock", None)
            pipeline = getattr(self, "_first_chunk_pipeline", None)
            if pipeline_lock is None or pipeline is None:
                first_sequence = None
                first_jlog_missing = False
                first_window_start_s = None
            else:
                with pipeline_lock:
                    first_sequence = pipeline["sequence"]
                    first_jlog_missing = (
                        pipeline["first_jlog_start_device_ms"] is None
                    )
                    first_window_start_s = self._finite_or_none(
                        pipeline.get("window_start_s")
                    )
            mapped_start_s = None
            if first_jlog_missing and first_sequence == expected.chunk_sequence:
                mapped_end_s = None
                mapping_basis = None
                if (
                    self._device_clock_offset_s is not None
                    and self._clock_basis == "probe-midpoint"
                ):
                    mapped_start_s = (
                        start_ms / 1000.0 + self._device_clock_offset_s
                    )
                    mapped_end_s = (
                        end_ms / 1000.0 + self._device_clock_offset_s
                    )
                    mapping_basis = self._clock_basis
                self._update_first_chunk_pipeline(
                    expected.chunk_sequence,
                    first_jlog_command=command,
                    first_jlog_start_device_ms=start_ms,
                    first_jlog_end_device_ms=end_ms,
                    first_jlog_received_s=float(received_s),
                    first_jlog_start_engine_s=mapped_start_s,
                    first_jlog_end_engine_s=mapped_end_s,
                    clock_mapping_basis=mapping_basis,
                )
            if first_sequence == expected.chunk_sequence and command.startswith("w "):
                with pipeline_lock:
                    first_wait_missing = (
                        pipeline["first_wait_start_device_ms"] is None
                    )
                if first_wait_missing:
                    try:
                        requested_ms = float(command.split()[1])
                    except (IndexError, ValueError, OverflowError):
                        requested_ms = None
                    if requested_ms is not None and not math.isfinite(requested_ms):
                        requested_ms = None
                    self._update_first_chunk_pipeline(
                        expected.chunk_sequence,
                        first_wait_jlog_command=command,
                        first_wait_requested_ms=requested_ms,
                        first_wait_start_device_ms=start_ms,
                        first_wait_end_device_ms=end_ms,
                        first_wait_received_s=float(received_s),
                    )
            if command != expected.command:
                self._fail_observation(
                    f"chunk={expected.chunk_sequence} 命令失配："
                    f"expected={expected.command!r} actual={command!r}"
                )
            if first_jlog_missing and first_sequence == expected.chunk_sequence:
                self._maybe_apply_startup_timing_trial(
                    mapped_start_s, first_window_start_s
                )
            self._expected_commands.popleft()
            self._observed_commands += 1
            accepted_token = int(expected.receipts[-1]['action_token']) if expected.receipts else None
            input_transaction = None
            if getattr(self, 'life_feedback_enabled', False) and not getattr(self, '_geometry_input_proof_disabled_reason', None):
                try:
                    input_transaction = self._observe_input_transaction(command, start_ms / 1000, end_ms / 1000,
                        publication_context=(expected.publication_clock_key, expected.publication_provenance))
                except Exception as exc:
                    self._geometry_input_proof_disabled_reason = 'input-transaction:' + type(exc).__name__
                    self._observed_touch_transaction = None
            self._calibrator.observe(event)
            wait_estimator = getattr(self, "_wait_cost_estimator", None)
            if wait_estimator is not None:
                wait_estimator.observe(event)
            observe = getattr(self._session, "observe_minitouch_log", None)
            if observe is not None:
                observe(event)
            owner_observe_s = None
            if expected.receipts:
                # d/m/u 只是排入当前事务；其后的 c 完成 input_sync 后触控
                # 才对系统可见，因此用 commit 的 end 作为保守执行时刻。
                device_commit_s = end_ms / 1000.0
                if self._device_clock_offset_s is None:
                    if self._require_probe:
                        self._fail_observation("正式动作开始前缺少探测时钟映射")
                    first_planned_s = float(
                        expected.receipts[0]["planned_engine_s"]
                    )
                    self._device_clock_offset_s = (
                        first_planned_s - device_commit_s
                    )
                    self._clock_basis = "first-action-relative"
                actual_s = device_commit_s + self._device_clock_offset_s
                if self.life_feedback_enabled:
                    signed = [(actual_s - float(row["planned_engine_s"])) * 1000
                              for row in expected.receipts]
                    # 一个 commit 只算一个可信样本；双押不能凑足三份证据。
                    if self._clock_basis != "first-action-relative":
                        if len(self._phase_receipts) == self._phase_receipts.maxlen:
                            self._phase_receipts_dropped += 1
                        self._phase_receipts.append((self._observed_commands, actual_s,
                            median([abs(error) for error in signed]), median(signed),
                            float(expected.receipts[0]["planned_engine_s"]), self._clock_uncertainty_ms))
                    transient_at, release_at = self._feedback_input_snapshot
                    for row in expected.receipts:
                        kind = row.get("action_kind")
                        if kind in {"tap", "flick"}:
                            transient_at = actual_s
                            if row.get("command") == "d":
                                # 新切片归属只认瞬态 DOWN，旧队列迟执行不能冒充新效果。
                                self._feedback_transient_snapshot = (
                                    float(row["planned_engine_s"]), actual_s,
                                    int(row["action_token"]), expected.chunk_sequence,
                                )
                        if kind == "up" or (kind == "flick" and row.get("command") == "m"):
                            release_at = actual_s
                    self._feedback_input_snapshot = (transient_at, release_at)
                for receipt in expected.receipts:
                    token = int(receipt["action_token"])
                    if token in self._observed_action_tokens:
                        self._fail_observation(f"重复动作回执 token={token}")
                    planned_s = float(receipt["planned_engine_s"])
                    if owner_observe_s is None:
                        try:
                            owner_observe_s = self._clock()
                        except Exception:
                            pass
                    observed = self._session.observe_execution(
                        planned_s, actual_s, 1
                    )
                    if not bool(observed):
                        self._fail_observation(
                            f"PlaybackSession 拒绝动作回执 token={token}"
                        )
                    self._observed_action_tokens.add(token)
                    self._execution_timing.observe(
                        token, expected.chunk_sequence,
                        self._first_action_anchor_s,
                        planned_s, actual_s, float(received_s),
                    )
                    if (self.life_feedback_enabled and self._clock_basis == "probe-midpoint"
                            and receipt.get("action_kind") in {"tap", "flick"}
                            and receipt.get("command") == "d"):
                        # 只发布已被会话接受的执行回执，消费者不遍历 owner 的可变 deque。
                        source = NativeFeedbackInput(self._run_id, planned_s, actual_s,
                            token, expected.chunk_sequence, self._clock_uncertainty_ms, device_commit_s)
                        if len(self._feedback_input_history) == 64:
                            self._feedback_input_history_dropped += 1
                        self._feedback_input_history = (*self._feedback_input_history, source)[-64:]
                    if self._drift_rate_estimator is not None:
                        self._chunk_drift_points.setdefault(
                            int(expected.chunk_sequence), []
                        ).append((
                            planned_s - self._first_action_anchor_s,
                            (actual_s - planned_s) * 1000.0,
                        ))
                if self.life_feedback_enabled and not getattr(self, "_execution_commit_disabled_reason", None):
                    try:
                        if getattr(self, '_random_great_identity_enabled', False):
                            self._publish_execution_commit(device_commit_s, actual_s, float(received_s), expected,
                                input_start_device_s=input_transaction[0] if input_transaction is not None else None,
                                input_start_cursor=input_transaction[1] if input_transaction is not None else None,
                                commit_start_device_s=start_ms / 1000,
                                input_clock_key=input_transaction[2] if input_transaction is not None else None,
                                input_provenance=input_transaction[3] if input_transaction is not None else None)
                        else:
                            self._publish_execution_commit(device_commit_s, actual_s, float(received_s), expected)
                    except Exception as exc:
                        # 原会话已接受输入；附加证据失败只关闭此观察源，不倒改执行账本。
                        self._execution_commit_disabled_reason = type(exc).__name__
                        self._execution_commits = ()
                        try:
                            safe_print("NativeObservationClock commit_warning=" + type(exc).__name__, flush=True)
                        except Exception:
                            pass
                if (self.life_feedback_enabled and self._clock_basis == "probe-midpoint"
                        and not getattr(self, "_clock_relation_disabled_reason", None)):
                    try:
                        # 必须等整个 commit 的动作均被会话接受；双押仍只发布一笔关系证据。
                        self._publish_clock_relation(actual_s, float(received_s))
                    except Exception as exc:
                        self._clock_relation_disabled_reason = type(exc).__name__
                        self._clock_relation_samples = ()
                        try:
                            safe_print("NativeClockRelation disabled=" + type(exc).__name__, flush=True)
                        except Exception:
                            pass
                tickets = getattr(self, "_feedback_tickets", None)
                if tickets is not None and not getattr(self, "_feedback_ticket_disabled_reason", None):
                    try:
                        # RX 是真实执行后的宿主上界，只作渲染等待起点，不用于估算相位。
                        simple = getattr(self, '_simple_single_tap_feedback', False)
                        tickets.observe_commit(expected.receipts, float(received_s) if simple else actual_s, expected.chunk_sequence,
                            0.0 if simple else self._clock_uncertainty_ms if self._clock_basis == "probe-midpoint" else None,
                            device_actual_s=device_commit_s, execution_engine_s=actual_s if simple else None,
                            execution_engine_uncertainty_ms=(self._clock_uncertainty_ms
                                if simple and self._clock_basis == "probe-midpoint" else None))
                    except Exception as exc:
                        self._disable_feedback_tickets("observe-commit", exc)
            try:
                # 仅归属已经按连续命令序列接受的日志；不成为设备执行或释放证明。
                note_accept = getattr(self._device, 'note_log_owner_accept', None)
                if callable(note_accept):
                    note_accept(raw_cursor, self._clock(),
                        action_token=accepted_token,
                        owner_observe_s=owner_observe_s, formal_cursor=self._observed_commands)
            except Exception:
                pass
            if expected.last_in_chunk:
                self._complete_observed_chunk(expected)
        if self._playback_observation_started:
            self._session_report = dict(self._session.report())
            if self._final_chunk_published and not self._expected_commands:
                self._observation_complete.set()

    def _cancel_device_start(self, timeout_s: float) -> bool:
        """线性化取消与 probe 提交；无法取得锁时先封闭设备发布。"""
        budget = max(0.0, float(timeout_s))
        if self._device_start_commit_lock.acquire(timeout=budget):
            try:
                self._device_start_cancel.set()
            finally:
                self._device_start_commit_lock.release()
            return True

        # worker 可能已经通过锁内检查但尚未真正 publish。先把生产设备置为
        # closed，再提交取消标志；这样迟到调用会在设备边界被拒绝。
        self._emergency_stop_device_with_budget(min(0.02, budget))
        self._device_start_cancel.set()
        return False

    def _emergency_stop_device_with_budget(self, timeout_s: float) -> bool:
        """串行执行本地紧急断开，避免多个失败路径并发 close/kill。"""
        budget = max(0.0, float(timeout_s))
        if budget <= 0 or not self._device_cleanup_lock.acquire(timeout=budget):
            return False
        started = time.monotonic()
        try:
            bounded_stop = getattr(
                self._device, "emergency_stop_with_deadline", None
            )
            if callable(bounded_stop):
                result = bounded_stop(
                    max(0.0, budget - (time.monotonic() - started))
                )
            else:
                result = self._device.emergency_stop()
            return result is True
        except Exception:  # noqa: BLE001 - 调用方继续走设备端 kill
            return False
        finally:
            self._device_cleanup_lock.release()

    def _stop_device_with_budget(self, timeout_s: float) -> bool:
        """串行执行设备清理；没有显式 True 就不能视为释放成功。"""
        budget = max(0.0, float(timeout_s))
        if budget <= 0 or not self._device_cleanup_lock.acquire(timeout=budget):
            return False
        started = time.monotonic()
        try:
            bounded_stop = getattr(self._device, "stop_with_deadline", None)
            if callable(bounded_stop):
                result = bounded_stop(
                    max(0.0, budget - (time.monotonic() - started))
                )
            else:
                result = self._device.stop()
            return result is True
        except Exception:  # noqa: BLE001 - 调用方统一记录 fail-closed 证据
            return False
        finally:
            self._device_cleanup_lock.release()

    def _start_device(self) -> None:
        startup_options = {}
        try:
            if getattr(self, '_native_clock_trial', False):
                identity = probe_native_boot_identity(self._native_adb_path, self._native_serial,
                    cancelled=self._device_start_cancel.is_set)
                if self._device_start_cancel.is_set():
                    raise RuntimeError("Native 设备 claim 准备已取消")
                claim = NativeRunDeviceClaim(Path(__file__).resolve().parents[2], identity['boot_id'], self._run_id,
                                             borrow=self._borrowed_device_lease)
                claim.acquire()
                self._native_device_claim = claim
                if isinstance(self._device, NativeMinitouchDevice):
                    startup_options["rollback_boot_id"] = claim.boot_id
                elif self._device_start_cancel.is_set():
                    claim.stopping()
                    raise RuntimeError("Native 设备 claim 已取消")
            self._device.start(cancel_event=self._device_start_cancel, **startup_options)
            # 与 stop 的取消提交共用一把锁：锁内检查通过后可能先完成一次
            # probe，但 stop 必须随后取得锁并清理；反过来则绝不允许迟到发布。
            with self._device_start_commit_lock:
                if self._device_start_cancel.is_set():
                    raise RuntimeError("minitouch 准备已取消")
                # 首读延迟探测：发一条 w 0，回读 jlog 估计 publish->设备读取的
                # 单程延迟，用它对齐整曲脚本的绝对起点。
                self._publish_startup_probe_locked()
            if self._device_start_cancel.is_set():
                raise RuntimeError("minitouch probe 完成时准备已取消")
            if getattr(self, '_native_clock_trial', False) and self.life_feedback_enabled:
                self._start_native_clock_observer()
            print(
                "NativeMinitouch device_ready "
                f"max={self._device.max_x}x{self._device.max_y} "
                f"contacts={self._device.max_contacts}",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001 - 后续由主循环 fail-closed
            cancelled = self._device_start_cancel.is_set()
            if startup_options:
                self._native_startup_rollback_status = self._device.startup_rollback_status
            cleanup_ok = (self._native_startup_rollback_status is None
                          and self._stop_device_with_budget(0.5))
            if not cancelled:
                self._device_error = f"{type(exc).__name__}: {exc}"
            print(
                "NativeMinitouch device_start_cancelled "
                if cancelled
                else "NativeMinitouch device_start_failed ",
                f"reason={type(exc).__name__}: {exc} "
                f"cleanup_confirmed={str(cleanup_ok).lower()} "
                f"startup_rollback={self._native_startup_rollback_status}",
                flush=True,
            )
            if getattr(self, '_native_clock_trial', False):
                # 准备失败未进入演奏时，先封闭迟到probe/observer，再允许附加清理。
                with self._device_start_commit_lock:
                    self._device_start_cancel.set()
                    no_input = not self._playback_observation_started
                # 无输入终态与stop接管必须原子决定，不能在检查后被stop抢先进入释放。
                with self._native_stop_lifecycle_lock:
                    if no_input and not self._native_input_stop_requested.is_set():
                        try:
                            self._stop_native_clock_observer()
                        finally:
                            self._native_observer_cleanup_allowed.set()
        finally:
            prepared = getattr(self, '_native_ownership_setup_done', None)
            if prepared is not None:
                prepared.set()

    def _start_native_clock_observer(self):
        try:
            # 只在线程创建的本地提交窗口内互斥；后台 helper 自己处理 ADB，不阻输入。
            with self._device_start_commit_lock:
                if self._device_start_cancel.is_set():
                    return
                if self._observation_clock is None:
                    self._observation_clock = NativeClockObserver(self._run_id,
                        lease_current=self._native_device_claim.current,
                        adb_path=self._native_adb_path, serial=self._native_serial,
                        cleanup_allowed=self._native_observer_cleanup_allowed,
                        wide_probe_retry_enabled=self._native_clock_trial,
                        )
                self._observation_clock.start()
        except Exception as exc:
            self._native_ownership_warning = "observer-start:" + type(exc).__name__

    def _stop_native_clock_observer(self):
        claim = getattr(self, '_native_device_claim', None)
        if claim is not None:
            try:
                claim.stopping()
            except Exception as exc:
                self._native_ownership_warning = "claim-stop:" + type(exc).__name__
        source = getattr(self, '_observation_clock', None)
        if getattr(self, '_native_clock_trial', False) and source is not None:
            try:
                source.request_stop()
            except Exception as exc:
                self._native_ownership_warning = "observer-stop:" + type(exc).__name__

    def _finish_native_ownership(self):
        try:
            if not self._native_ownership_setup_done.wait(1.0):
                self._native_ownership_warning = 'claim-setup-not-terminal'
                return
            source = self._observation_clock
            terminal = source is None or source.wait_closed(3.1)
            claim = self._native_device_claim
            if claim is not None:
                startup_rollback = getattr(self, "_native_startup_rollback_status", None) == "confirmed"
                if startup_rollback:
                    startup_worker = self._device_thread
                    if startup_worker is not None:
                        startup_worker.join(0.05)
                    owner = self._publisher_thread
                    startup_rollback = (startup_worker is not None and not startup_worker.is_alive()
                                        and (owner is None or not owner.is_alive()))
                    if not startup_rollback:
                        self._native_ownership_warning = "startup-worker-not-terminal"
                claim.stopping()
                claim.finish(input_released=self._release_confirmed is True, observer_terminal=terminal,
                             startup_rollback=startup_rollback)
            if not terminal:
                self._native_ownership_warning = 'observer-worker-not-terminal'
        except Exception as exc:
            self._native_ownership_warning = 'claim-finish:' + type(exc).__name__
        finally:
            self._native_ownership_cleanup_done.set()

    def wait_native_cleanup(self, timeout_s=0):
        """仅供运行器/非热路径收束；必要输入释放凭据仍由原 stop 单独决定。"""
        if not getattr(self, '_native_clock_trial', False):
            return True
        if not self._native_ownership_cleanup_done.wait(max(0, min(float(timeout_s), 5))):
            return False
        claim = self._native_device_claim
        return (self._native_ownership_setup_done.is_set()
                and (claim is None or claim.report()['settled']))

    def _native_clock_observer_report(self):
        source = getattr(self, '_observation_clock', None)
        if source is None:
            return {'enabled': getattr(self, '_native_clock_trial', False), 'configured': False}
        reader = getattr(source, 'report', None)
        if not callable(reader):
            return {'enabled': getattr(self, '_native_clock_trial', False), 'configured': True}
        try:
            return {'enabled': getattr(self, '_native_clock_trial', False), 'configured': True, **reader()}
        except Exception as exc:
            return {'enabled': getattr(self, '_native_clock_trial', False), 'report_warning': type(exc).__name__}
    def arm(self) -> None:
        """在 photogate 前异步准备设备和 C++ 会话。"""
        if self._state in {"arming", "armed", "ready"}:
            if self._publisher_error is not None:
                raise RuntimeError(self._publisher_error)
            return
        if self._state != "idle":
            raise RuntimeError(f"Native 会话无法从 {self._state} 状态 arm")
        self._publisher_thread = threading.Thread(
            target=self._publisher_loop,
            name="native-playback-owner",
            daemon=True,
        )
        self._publisher_thread.start()
        if not bool(
            self._submit_session("arm", self._actions, dict(self._config))
        ):
            raise RuntimeError("C++ PlaybackSession arm 失败")
        self._state = "arming"
        self._device_start_cancel.clear()
        self._device_thread = threading.Thread(
            target=self._start_device,
            name="native-minitouch-start",
            daemon=True,
        )
        if self._native_clock_trial:
            self._native_ownership_setup_done.clear()
        try:
            self._device_thread.start()
        except Exception:
            self._native_ownership_setup_done.set()
            raise

    def wait_until_ready(self, timeout_s: float, *, wait_observer=None, should_stop=None) -> bool:
        """等待设备握手完成，但不观察 photogate，也不启动演奏。"""
        if timeout_s <= 0:
            raise ValueError("timeout_s 必须大于 0")
        if self._state not in {"arming", "armed", "ready"}:
            raise RuntimeError("必须先 arm Native 会话")
        device_thread = self._device_thread
        if device_thread is None:
            raise RuntimeError("minitouch 准备线程未启动")
        if should_stop is not None and should_stop():
            raise InterruptedError("用户已停止任务")
        deadline = time.monotonic() + float(timeout_s)
        observer_calls = 0
        last_observation = float("-inf")
        def observe_wait():
            nonlocal observer_calls, last_observation, wait_observer
            if should_stop is not None and should_stop():
                raise InterruptedError("用户已停止任务")
            now = time.monotonic()
            if wait_observer is None or observer_calls >= 40 or now >= deadline or now-last_observation < .1:
                return
            last_observation = now
            observer_calls += 1
            try:
                wait_observer()
            except InterruptedError:
                raise
            except Exception as exc:
                safe_print(f"NativePrearm opening_warning={type(exc).__name__}: {exc}", flush=True)
                wait_observer = None
            if should_stop is not None and should_stop():
                raise InterruptedError("用户已停止任务")

        if wait_observer is None and should_stop is None:
            device_thread.join(timeout=max(0.0, deadline - time.monotonic()))
        else:
            # 仅开场截图拆分等待；不增加ready总预算，也不为采样延后已到达的ready。
            while device_thread.is_alive() and time.monotonic() < deadline:
                if should_stop is not None and should_stop():
                    raise InterruptedError("用户已停止任务")
                device_thread.join(timeout=min(.05, max(0.0, deadline-time.monotonic())))
                if device_thread.is_alive():
                    observe_wait()
        if device_thread.is_alive():
            self._state = "failed"
            self._cancel_device_start(0.05)
            self._emergency_stop_device_with_budget(0.05)
            raise RuntimeError(
                f"minitouch 在 {float(timeout_s):g} 秒内未 ready"
            )
        if self._device_error is not None:
            self._state = "failed"
            raise RuntimeError(f"minitouch 准备失败：{self._device_error}")
        if not self._device.connected:
            self._state = "failed"
            raise RuntimeError("minitouch 准备结束但未建立连接")
        if self._require_probe:
            if wait_observer is None and should_stop is None:
                probe_ready = self._probe_complete.wait(timeout=max(0.0, deadline-time.monotonic()))
            else:
                probe_ready = self._probe_complete.is_set()
                while not probe_ready and time.monotonic() < deadline:
                    if should_stop is not None and should_stop():
                        raise InterruptedError("用户已停止任务")
                    probe_ready = self._probe_complete.wait(timeout=min(.05,max(0.0,deadline-time.monotonic())))
                    if not probe_ready:
                        observe_wait()
        else:
            probe_ready = True
        if not probe_ready and self._probe_complete.is_set():
            probe_ready = True
        if not probe_ready:
            self._state = "failed"
            self._cancel_device_start(0.05)
            self._emergency_stop_device_with_budget(0.05)
            raise RuntimeError(f"minitouch 启动探测在 {float(timeout_s):g} 秒内未完成")
        if should_stop is not None and should_stop():
            raise InterruptedError("用户已停止任务")
        if self._require_probe and getattr(self, '_startup_probe_refinement_enabled', False):
            self._refine_startup_probe(deadline, observe_wait, should_stop)
        if self._state == "arming":
            self._state = "armed"
        return True

    def configure_timing_offset(self, offset_ms: int) -> None:
        """只在首拍启动前替换本局冻结的 Profile 时延。"""
        if self._state not in {"idle", "arming", "armed", "ready"}:
            raise RuntimeError("Native timing offset 只允许在启动前设置")
        value = int(offset_ms)
        self._frozen_timing_offset_ms = value
        self._config["press_bias_ms"] = value

    def random_great_requires_contact_capacity(self) -> bool:
        return bool(self._random_great_report.get("selected_with_active_hold", 0))

    def random_great_contact_capacity(self) -> int | None:
        """只读已完成的握手值，不进行设备查询。"""
        value = getattr(self._device, "max_contacts", None)
        return value if type(value) is int else None

    def configure_environment(self, environment) -> None:
        """冻结游戏时钟恢复环境，首音始终由判定线门控确认。"""
        config = getattr(self, "_config", {})
        self._game_clock_environment = (environment if config.get("judgement_y") == TOUCH_Y
            and tuple(config.get("lane_centers", ())) == tuple(LANE_CENTERS) else None)

    def observe_start_frame_metadata(self, metadata):
        self._start_frame_metadata = dict(metadata)

    def opening_gate_snapshot(self):
        """仅供可选开场截图读取小型既有状态，不改变首音门控。"""
        gate = self._photogate
        events = gate._significant_events
        event = dict(events[-1]) if events else None
        event_observed_s = (None if event is None or gate._observed_since_s is None else
                            gate._observed_since_s + float(event["elapsed_ms"]) / 1000.0)
        return {"gate_event": event, "gate_event_observed_s": event_observed_s,
                "frozen": gate.frozen, "change_score": gate.last_change_score,
                "trigger_source": gate.trigger_source, "triggered": gate.triggered}

    def observe_start_frame(self, image: Any, now: float) -> float | None:
        """只观察首拍门控；触发时设备未就绪则立即失败。"""
        metadata = getattr(self, "_start_frame_metadata", {})
        if metadata.get("reused") is True:
            return None
        sequence = metadata.get("sequence")
        has_sequence = isinstance(sequence, int) and not isinstance(sequence, bool)
        if has_sequence:
            previous = getattr(self, "_start_last_sequence", None)
            if previous is not None and sequence <= previous:
                return None
            self._start_last_sequence = sequence
        # 同一张截图只能推进一次门控；重复轮询不能改写首音时间参考。
        setter = getattr(self._photogate, "set_frame_metadata", None)
        try:
            if callable(setter):
                setter(getattr(self, "_start_frame_metadata", {}))
        except Exception as exc:
            self._start_evidence_warning = "首音元数据诊断失败：" + type(exc).__name__
        anchor = self._photogate.observe(image, now)
        if anchor is None:
            return None
        # Profile 正值表示提前输入，仅在首拍映射时折入绝对锚点。
        adjusted_anchor = float(anchor) - self._frozen_timing_offset_ms / 1000.0 - self._first_read_delay_s
        remaining_budget_s = adjusted_anchor - float(now)
        self._start_decision = {
            "source": self._photogate.trigger_source,
            "confidence": (
                getattr(self._photogate, "_trigger_evidence", None)
                or {}
            ).get("confidence"),
            "observed_s": float(now),
            "gate_anchor_s": float(anchor),
            "profile_timing_offset_ms": self._frozen_timing_offset_ms,
            "first_read_delay_s": self._first_read_delay_s,
            "remaining_first_action_budget_s": remaining_budget_s,
        }
        try:
            packet = getattr(self._photogate, "_trigger_evidence", None)
            if (packet is not None and getattr(self, "_start_evidence_ticket", None) is None
                    and getattr(self, "_start_evidence_writer", None) is not None):
                packet = {**packet, "schema_version": 1, "run_id": self._run_id,
                    "profile_timing_offset_ms": self._frozen_timing_offset_ms,
                    "probe_first_read_s": self._first_read_delay_s,
                    "chart_first_due_s": self._actions[0]["due_s"],
                    "final_anchor_s": adjusted_anchor}
                rois = tuple(item[0] for item in self._photogate._diagnostic_pair)
                packet["remaining_first_action_budget_s"] = remaining_budget_s
                self._start_evidence_ticket = self._start_evidence_writer.submit(self._run_id, rois, packet)
        except Exception as exc:
            self._start_evidence_warning = "首音证据入队失败：" + type(exc).__name__
        if self._device_error is not None:
            self._state = "failed"
            raise RuntimeError(f"minitouch 准备失败：{self._device_error}")
        if (
            getattr(self, "_stale_start_capture_guard_enabled", False)
            and self._photogate.trigger_source in ("interpolated-threshold-crossing", "direct-threshold")
            and has_sequence
            and sequence > 0
            and metadata.get("reused") is False
        ):
            request_s = metadata.get("request_s")
            done_observed_s = metadata.get("first_done_observed_s")
            if (
                type(request_s) in (int, float)
                and type(done_observed_s) in (int, float)
                and 0.0 <= request_s <= done_observed_s <= now
                and math.isfinite(now)
            ):
                # 完成观察是宿主轮询上界，只量化等待，不用于重估游戏相位。
                request_wait_s = done_observed_s - request_s
                self._start_decision["capture_request_wait_ms"] = request_wait_s * 1000.0
                if request_wait_s >= 0.500 and remaining_budget_s <= -0.150:
                    self._start_decision["rejection_reason"] = "stale-async-start-capture"
                    self._state = "failed"
                    raise NativeStaleStartCaptureError(
                        f"首音截图请求等待 {request_wait_s * 1000.0:.1f} ms，"
                        f"首动作预算 {remaining_budget_s * 1000.0:+.1f} ms，已拒绝启动 Native 输入"
                    )
        if (
            self._device_thread is None
            or self._device_thread.is_alive()
            or not self._device.connected
        ):
            self._state = "failed"
            self._cancel_device_start(0.05)
            self._emergency_stop_device_with_budget(0.05)
            raise RuntimeError("首拍已到达，但 minitouch 尚未 ready")
        self._state = "ready"
        return adjusted_anchor

    def _publish_chunk(self, chunk: dict[str, object]) -> bool:
        """把 C++ 会话给出的绝对时刻切片编译后原样追加到设备队列。"""
        callback_entry_s = self._diagnostic_clock_s()
        sequence = -1
        record_first = False
        try:
            sequence = int(chunk["sequence"])
            record_first = self._begin_first_chunk_pipeline(
                chunk, callback_entry_s
            )
            actions: list[dict[str, object]] = []
            for item in list(chunk.get("actions", [])):
                entry = dict(item)
                action = dict(entry["action"])
                action["due_s"] = float(entry["engine_due_s"])
                actions.append(action)
            future_down_reservations: list[dict[str, object]] = []
            for item in list(chunk.get("future_down_reservations", [])):
                entry = dict(item)
                action = dict(entry["action"])
                action["due_s"] = float(entry["engine_due_s"])
                future_down_reservations.append(action)
            used_offsets = self._compiler.offsets
            compile_start_s = self._diagnostic_clock_s()
            residual_before = self._compiler_timing_trial_report()["residual_ms"]
            if record_first:
                self._update_first_chunk_pipeline(
                    sequence, compile_start_s=self._diagnostic_clock_s()
                )
            script = list(self._compiler.compile(
                actions,
                dict(self._config, song_offset_s=0.0, press_bias_ms=0),
                float(chunk["window_start_s"]),
                bool(chunk.get("final_chunk", False)),
                float(chunk["window_end_s"]),
                future_down_reservations,
            ))
            compile_end_s = self._diagnostic_clock_s()
            residual_after = self._compiler_timing_trial_report()["residual_ms"]
            if record_first:
                self._update_first_chunk_pipeline(
                    sequence, compile_end_s=self._diagnostic_clock_s()
                )
            commands = [str(line).strip() for line in script]
            if not commands or any(not command for command in commands):
                raise RuntimeError("TouchScriptCompiler 生成了空命令行")
            commands = self._apply_touch_surface_mapping(commands)
            if record_first:
                self._update_first_chunk_pipeline(
                    sequence, mapping_end_s=self._diagnostic_clock_s()
                )
            receipt_by_commit: dict[int, list[dict[str, object]]] = {}
            identity_chain = getattr(self, '_random_great_feedback_identity_chain', None)
            identity_eligible = set()
            if identity_chain is not None and not self._random_great_feedback_disabled_reason:
                try:
                    identity_chain.register_chunk(sequence, list(chunk.get('actions', [])), registered_host_s=self._clock())
                    identity_eligible = {identity_chain.plan.identity_for(item['action']).ordinal
                        for item in chunk.get('actions', []) if self._feedback_single_taps.eligible(item['action'])}
                except Exception as exc:
                    self._disable_feedback_tickets('source-identity', exc)
            eligibility = getattr(self, "_feedback_single_taps", None)
            eligible_due = set()
            if eligibility is not None:
                try:
                    for item in chunk.get("actions", []):
                        if eligibility.eligible(item["action"]):
                            eligible_due.add(round(float(item["engine_due_s"]), 6))
                except Exception as exc:
                    self._disable_feedback_tickets("eligibility", exc)
                    eligible_due.clear()
            receipt_source_lines: set[int] = set()
            new_tokens: set[int] = set()
            for receipt in self._execution_receipts():
                receipt = dict(receipt)
                receipt["feedback_single_tap"] = (receipt.get("action_kind") == "tap"
                    and receipt.get("command") == "d"
                    and round(float(receipt["planned_engine_s"]), 6) in eligible_due)
                if getattr(self, '_random_great_identity_enabled', False):
                    receipt['feedback_single_tap'] = False
                    if identity_chain is not None and not self._random_great_feedback_disabled_reason:
                        try:
                            receipt.update(identity_chain.bind_receipt(receipt))
                            receipt['feedback_single_tap'] = (self._random_great_feedback_enabled
                                and receipt['identity_ordinal'] in identity_eligible
                                and not receipt['intentional_random_great']
                                and receipt.get('action_kind') == 'tap' and receipt.get('command') == 'd')
                        except Exception as exc:
                            self._disable_feedback_tickets('receipt-identity', exc)
                line_index = int(receipt["line_index"])
                token = int(receipt["action_token"])
                if line_index < 0 or line_index >= len(commands):
                    raise RuntimeError(
                        f"动作回执行号越界：line={line_index} "
                        f"size={len(commands)}"
                    )
                if line_index in receipt_source_lines:
                    raise RuntimeError(f"动作回执行号重复：line={line_index}")
                if token in self._published_action_tokens or token in new_tokens:
                    raise RuntimeError(f"动作回执 token 重复：token={token}")
                receipt_command = str(receipt["command"])
                if commands[line_index].split(" ", 1)[0] != receipt_command:
                    raise RuntimeError(
                        "动作回执命令不匹配："
                        f"line={line_index} receipt={receipt_command!r} "
                        f"script={commands[line_index]!r}"
                    )
                commit_index: int | None = None
                for candidate in range(line_index + 1, len(commands)):
                    candidate_kind = commands[candidate].split(" ", 1)[0]
                    if candidate_kind == "c":
                        commit_index = candidate
                        break
                    if candidate_kind == "w":
                        break
                if commit_index is None:
                    raise RuntimeError(
                        f"动作回执后缺少同相位 commit：line={line_index}"
                    )
                receipt_source_lines.add(line_index)
                receipt_by_commit.setdefault(commit_index, []).append(receipt)
                new_tokens.add(token)
            if record_first:
                self._update_first_chunk_pipeline(
                    sequence, receipt_end_s=self._diagnostic_clock_s()
                )
            publication_key = publication_provenance = None
            try:
                publication_key, publication_provenance = self._input_observation_context()
            except Exception as exc:
                self._geometry_input_proof_disabled_reason = 'publication-context:' + type(exc).__name__
            records = [
                _ExpectedCommand(
                    command=command,
                    chunk_sequence=sequence,
                    receipts=tuple(receipt_by_commit.get(index, ())),
                    last_in_chunk=index == len(commands) - 1,
                    publication_clock_key=publication_key,
                    publication_provenance=publication_provenance,
                    used_offsets=(
                        used_offsets if index == len(commands) - 1 else None
                    ),
                )
                for index, command in enumerate(commands)
            ]
            if record_first:
                self._update_first_chunk_pipeline(
                    sequence, records_end_s=self._diagnostic_clock_s()
                )
            final_chunk = bool(chunk.get("final_chunk", False))
            if (
                final_chunk
                and len(self._published_action_tokens) + len(new_tokens)
                != len(self._actions)
            ):
                raise RuntimeError(
                    "最终切片的动作回执不完整："
                    f"receipts="
                    f"{len(self._published_action_tokens) + len(new_tokens)} "
                    f"planned={len(self._actions)}"
                )
            payload = "".join(command + "\n" for command in commands)
            payload_bytes = len(payload.encode("utf-8"))
            if record_first:
                self._update_first_chunk_pipeline(
                    sequence,
                    payload_end_s=self._diagnostic_clock_s(),
                    payload_bytes=payload_bytes,
                )
            if record_first:
                self._update_first_chunk_pipeline(
                    sequence, socket_send_begin_s=self._diagnostic_clock_s()
                )
            publish_start_s = self._diagnostic_clock_s()
            publish_success = False
            try:
                self._device.publish(payload)
                publish_success = True
            finally:
                self._record_chunk_timing({
                    "event": "publish", "sequence": sequence,
                    "callback_entry_s": callback_entry_s,
                    "compile_start_s": compile_start_s, "compile_end_s": compile_end_s,
                    "publish_start_s": publish_start_s,
                    "publish_end_s": self._diagnostic_clock_s(),
                    "publish_success": publish_success,
                    "window_start_s": float(chunk["window_start_s"]),
                    "window_end_s": float(chunk["window_end_s"]),
                    "commands": len(commands), "used_offsets": self._offsets_to_dict(used_offsets),
                    "residual_before_ms": residual_before, "residual_after_ms": residual_after,
                })
                if record_first:
                    diagnostics = getattr(
                        self._device, "last_publish_diagnostics", None
                    )
                    if callable(diagnostics):
                        try:
                            diagnostics = diagnostics()
                        except Exception:  # noqa: BLE001 - 诊断不能覆盖发布错误
                            diagnostics = None
                    try:
                        values = (
                            dict(diagnostics)
                            if diagnostics is not None
                            else {}
                        )
                    except (TypeError, ValueError):
                        values = {}
                    self._update_first_chunk_pipeline(
                        sequence,
                        socket_send_end_s=self._diagnostic_clock_s(),
                        send_calls=self._int_or_none(values.get("send_calls")),
                        sent_bytes=self._int_or_none(values.get("sent_bytes")),
                        send_success=(
                            bool(values["success"])
                            if "success" in values else None
                        ),
                    )
            tickets = getattr(self, "_feedback_tickets", None)
            if tickets is not None and not getattr(self, "_feedback_ticket_disabled_reason", None):
                try:
                    tickets.publish_receipts([receipt for rows in receipt_by_commit.values() for receipt in rows],
                        published_until_s=float(chunk["window_end_s"]), final_chunk=bool(chunk.get("final_chunk", False)))
                except Exception as exc:
                    self._disable_feedback_tickets("publish-receipts", exc)
            self._expected_commands.extend(records)
            phase_event = getattr(self, "_phase_applied_pending", None)
            if phase_event is not None and actions:
                phase_event.update({"chunk_sequence": sequence,
                                    "first_adjusted_due_s": float(actions[0]["due_s"])})
                with self._phase_lock:
                    current = self.phase_status_snapshot()
                    if current.request_sequence == phase_event["sequence"] and current.state == "applied":
                        self._publish_phase_status(
                            replace(current, first_adjusted_due_s=float(actions[0]["due_s"]),
                                    first_affected_chunk_sequence=sequence,
                                    first_affected_action_token=min(new_tokens) if new_tokens else None),
                            "effect-published", applied_s=self._clock(),
                        )
                self._phase_applied_pending = None
            self._published_commands += len(records)
            self._published_action_tokens.update(new_tokens)
            if final_chunk:
                self._final_chunk_published = True
                self._final_window_end_s = float(chunk["window_end_s"])
            return True
        except Exception as exc:  # noqa: BLE001 - worker 将错误传播给主循环
            self._publish_error = f"{type(exc).__name__}: {exc}"
            return False

    @staticmethod
    def _rotate_touch_point(
        x: int,
        y: int,
        *,
        max_x: int,
        max_y: int,
        rotation: int,
    ) -> tuple[int, int]:
        """把逻辑横屏坐标映射回 minitouch 的物理触摸面坐标。"""
        if rotation == 1:
            # ROTATION_90：内容顺时针旋转 90°。
            return max_x - 1 - y, x
        if rotation == 3:
            # ROTATION_270：内容逆时针旋转 90°。
            return y, max_y - 1 - x
        if rotation == 2:
            # ROTATION_180。
            return max_x - 1 - x, max_y - 1 - y
        return x, y

    def _apply_touch_surface_mapping(
        self,
        commands: list[str],
    ) -> list[str]:
        """发布前统一旋转 d/m 的坐标，保证回执与 jlog 使用同一组坐标。"""
        max_x = int(getattr(self._device, "max_x", 0) or 0)
        max_y = int(getattr(self._device, "max_y", 0) or 0)
        rotation = int(getattr(self._device, "surface_rotation", 0) or 0)
        if rotation == 0 and max_y > max_x:
            # 物理面是竖屏而游戏截图是横屏时，即使没解析出旋转值也按
            # ROTATION_90 处理，避免坐标被压到同一列。
            rotation = 1
        if max_x <= 0 or max_y <= 0 or rotation == 0:
            return commands
        mapped: list[str] = []
        for command in commands:
            parts = command.split()
            if len(parts) < 4 or parts[0] not in {"d", "m"}:
                mapped.append(command)
                continue
            try:
                x = int(parts[2])
                y = int(parts[3])
            except ValueError:
                mapped.append(command)
                continue
            new_x, new_y = self._rotate_touch_point(
                x,
                y,
                max_x=max_x,
                max_y=max_y,
                rotation=rotation,
            )
            parts[2] = str(new_x)
            parts[3] = str(new_y)
            mapped.append(" ".join(parts))
        return mapped

    @staticmethod
    def _state_name(state: Any) -> str:
        value = getattr(state, "value", state)
        return str(value).rsplit(".", 1)[-1].lower()

    def _refresh_session_snapshot(self, state: Any | None = None) -> str:
        """只能由 owner 线程调用，统一发布会话快照。"""
        if state is None:
            state = self._session.poll()
        self._session_state = self._state_name(state)
        self._session_report = dict(self._session.report())
        if self._session_state in {"finished", "cancelled", "failed"}:
            self._session_terminal.set()
        return self._session_state

    def _finish_when_fully_published(self) -> bool:
        """最后一块已由设备完整回读后才标记 finish。"""
        report = dict(self._session.report())
        planned = int(report.get("planned", 0))
        sent = int(report.get("sent", 0))
        if (
            planned <= 0
            or sent < planned
            or not self._final_chunk_published
        ):
            self._session_report = report
            return False
        if self._expected_commands:
            self._session_report = report
            return False
        executed = int(report.get("executed", 0))
        if executed != planned:
            self._fail_observation(
                f"动作执行回执不完整：executed={executed} planned={planned}"
            )
        finish = getattr(self._session, "finish", None)
        if finish is None or not bool(finish("all-actions-executed")):
            self._refresh_session_snapshot()
            return False
        self._refresh_session_snapshot("finished")
        return True

    def _handle_owner_command(
        self, operation: str, arguments: tuple[object, ...]
    ) -> object:
        if operation == "arm":
            self._final_chunk_published = False
            result = bool(self._session.arm(*arguments))
            self._refresh_session_snapshot()
            return result
        if operation == "start":
            # 先吸收全部探测日志，再由 start 重置 C++ 校准窗口，
            # 避免迟到的 w 0 被计入正式演奏。
            self._observe_new_logs()
            if self._require_probe and not self._probe_complete.is_set():
                raise RuntimeError("minitouch 启动探测尚未完整回读")
            self._probe_expected.clear()
            self._playback_observation_started = True
            self._observation_cancelled = False
            self._observation_complete.clear()
            self._calibrator = native_engine.latency_calibrator()
            wait_estimator = getattr(self, "_wait_cost_estimator", None)
            if wait_estimator is not None:
                wait_estimator.reset()
            if not bool(self._session.start(*arguments)):
                self._refresh_session_snapshot()
                return False
            published = bool(self._session.publish())
            state = self._refresh_session_snapshot()
            if not published:
                if state == "failed":
                    return False
                raise RuntimeError("首个 Native 切片未发布")
            self._finish_when_fully_published()
            return True
        if operation == "cancel":
            if not getattr(self, "_playback_observation_started", False):
                self._freeze_cancelled_probe()
            # reset 后的 r/jlog 不属于谱面命令；取消只保留“不完整”证据，
            # 不把预期中断误报为命令失配。
            self._observation_cancelled = True
            self._cancelled_pending_commands = len(self._expected_commands)
            self._cancelled_pending_actions = len(
                self._published_action_tokens - self._observed_action_tokens
            )
            self._expected_commands.clear()
            self._observation_complete.clear()
            result = bool(self._session.cancel(*arguments))
            self._refresh_session_snapshot()
            return result
        if operation == "acknowledge_reset":
            # 只有 owner 能接触 PlaybackSession；主线程在设备端 r 回执后
            # 通过本命令同步确认 C++ 状态，再允许关闭 owner。
            self._observe_new_logs()
            if (
                self._session_state == "cancelling"
                and bool(getattr(self._device, "reset_executed", False))
            ):
                acknowledge = getattr(
                    self._session, "acknowledge_reset", None
                )
                if callable(acknowledge) and bool(acknowledge()):
                    return self._refresh_session_snapshot("cancelled")
            return self._refresh_session_snapshot()
        raise RuntimeError(f"未知 PlaybackSession 操作：{operation}")

    def _submit_session(
        self,
        operation: str,
        *arguments: object,
        timeout_s: float = 2.0,
    ) -> object:
        """向唯一 owner 提交会话操作，主线程不直接触碰 C++ 对象。"""
        owner = self._publisher_thread
        if owner is None or not owner.is_alive():
            raise RuntimeError("PlaybackSession owner 线程未运行")
        response: queue.Queue[object] = queue.Queue(maxsize=1)
        self._owner_commands.put((operation, arguments, response))
        try:
            outcome = response.get(timeout=timeout_s)
        except queue.Empty as exc:
            raise RuntimeError(
                f"PlaybackSession {operation} 操作超时"
            ) from exc
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    def _drive_session(self) -> None:
        """由 owner 线程高频补充切片并推进取消超时。"""
        self._observe_new_logs()
        if getattr(self, '_native_clock_trial', False):
            self._refresh_observation_views()
        if (
            self._session_state == "cancelling"
            and bool(getattr(self._device, "reset_executed", False))
        ):
            acknowledge = getattr(self._session, "acknowledge_reset", None)
            if callable(acknowledge) and bool(acknowledge()):
                self._refresh_session_snapshot("cancelled")
                return
        if (
            self._final_chunk_published
            and self._expected_commands
            and self._final_window_end_s is not None
            and self._clock() > self._final_window_end_s + 1.0
        ):
            self._fail_observation(
                "最终设备命令回读超时："
                f"pending={len(self._expected_commands)}"
            )
        if self._session_state == "running":
            self._consume_phase_candidate()
            cap = self._pending_phase_publish_cap()
            if cap is None:
                self._session.publish()
            else:
                self._session.publish(cap)
            if getattr(self, '_native_clock_trial', False):
                # 本块编译可能刚释放HOLD边界；在原TTL内复用全部门禁，不等下一轮错过窗口。
                self._consume_phase_candidate()
            if self._finish_when_fully_published():
                return
        state = self._refresh_session_snapshot()
        if state == "failed":
            reason = str(
                self._session_report.get("reason")
                or "C++ PlaybackSession failed"
            )
            raise RuntimeError(reason)

    def start(self, anchor_s: float) -> None:
        """把谱面第一动作映射到 photogate 给出的绝对单调时刻。"""
        if self._state != "ready" or not self._device.connected:
            raise RuntimeError("Native 会话未 ready，拒绝启动")
        self._first_action_anchor_s = float(anchor_s)
        if not bool(self._submit_session("start", self._first_action_anchor_s)):
            self._state = "failed"
            raise RuntimeError("C++ PlaybackSession start 失败")
        self._state = (
            "finished" if self._session_state == "finished" else "running"
        )
        print(
            "NativeMinitouch started "
            f"run_id={self._run_id} anchor_s={self._first_action_anchor_s:.6f} "
            f"planned={len(self._actions)} first_read_delay_ms="
            f"{self.first_read_delay_ms:.3f} "
            f"photogate={self._photogate.report()}",
            flush=True,
        )

    def _publisher_loop(self) -> None:
        """过渡期高频 owner；5Hz 页面监控不接触会话或队列。"""
        try:
            while True:
                command = None
                try:
                    command = self._owner_commands.get(
                        timeout=self._publisher_poll_s
                    )
                except queue.Empty:
                    pass
                if command is not None:
                    operation, arguments, response = command
                    if operation == "shutdown":
                        response.put(True)
                        return
                    try:
                        response.put(
                            self._handle_owner_command(operation, arguments)
                        )
                    except BaseException as exc:  # noqa: BLE001
                        response.put(exc)
                if self._session_state in {
                    "armed", "running", "cancelling"
                }:
                    self._drive_session()
        except Exception as exc:  # noqa: BLE001 - poll() 会在主线程重抛
            self._publisher_error = f"{type(exc).__name__}: {exc}"
            self._state = "failed"
            self._session_state = "failed"
            try:
                self._session_report = dict(self._session.report())
            except Exception:  # noqa: BLE001 - 保留原始 worker 错误
                pass
            self._session_terminal.set()
            try:
                self._observation_cancelled = True
                self._device.request_reset()
            finally:
                self._stop_device_with_budget(1.0)

    def poll(self, now: float) -> None:
        """5Hz 主循环只读取状态；滚动发布由独立 worker 驱动。"""
        del now
        if self._publisher_error is not None:
            raise RuntimeError(self._publisher_error)
        if self._device_error is not None:
            raise RuntimeError(self._device_error)
        if self._session_state == "failed":
            raise RuntimeError(
                str(
                    self._session_report.get("reason")
                    or "C++ PlaybackSession failed"
                )
            )
        if self._session_state in {"finished", "cancelled"}:
            self._state = self._session_state

    def set_terminal_reason(self, reason: str) -> None:
        """保存游戏层终态，避免与 Native 传输终态混成一个原因。"""
        self._game_terminal_reason = str(reason) if reason else None

    def feedback_input_eligible(self, now: float) -> bool:
        if getattr(self, '_native_clock_trial', False):
            inputs = self._mapped_feedback_inputs(now)
            if not any(source.host_upper_s <= now and 0 <= now - source.host_lower_s <= .6 for source in inputs):
                return False
            release_upper = self._feedback_release_host_upper_s
            # jlog 收到必晚于对应执行；仅用 RX 作为释放上界，绝不拿它估 offset。
            # 该上界跨 clock epoch 保留，避免旧 UP 不再可映射后永久等待释放窗口。
            if release_upper is not None and (not math.isfinite(release_upper) or now - release_upper < .15):
                return False
            return True
        transient_at, release_at = self._feedback_input_snapshot
        return 0 <= now - transient_at <= .6 and now - release_at >= .15

    def feedback_observation_snapshot(self):
        tickets = getattr(self, "_feedback_tickets", None)
        return tickets.snapshot() if tickets is not None and not getattr(self, "_feedback_ticket_disabled_reason", None) else None

    def _publish_clock_relation(self, actual_s, received_s):
        sample = NativeClockRelationSample(self._run_id, self._observed_commands,
            actual_s, received_s, self._clock_uncertainty_ms)
        history = getattr(self, "_clock_relation_samples", ())
        self._clock_relation_samples = (*history, sample)[-64:]

    def clock_relation_snapshot(self):
        """纯缓存读取，不等待 owner 锁，也不遍历可变回执容器。"""
        return (None if getattr(self, "_clock_relation_disabled_reason", None)
                else getattr(self, "_clock_relation_samples", ()))

    def observation_clock_snapshot(self):
        """只读独立观察源；缺失、外来 run 或异常都不借用旧 jlog 关系兜底。"""
        if (getattr(self, "_execution_commit_disabled_reason", None)
                or getattr(self, '_observation_mapping_disabled_reason', None)):
            self._lose_observation_reader()
            return None
        source = getattr(self, "_observation_clock", None)
        reader = getattr(source, "snapshot", None)
        if not callable(reader):
            self._lose_observation_reader()
            return None
        try:
            snapshot = reader()
            if not isinstance(snapshot, ObservationClockSnapshot) or snapshot.identity.run_id != self._run_id:
                self._lose_observation_reader()
                return None
            pinned = self._observation_pinned_identity
            if pinned is not None and pinned != snapshot.identity:
                self._lose_observation_reader()
                return None
            if snapshot is not self._observation_validated_snapshot:
                if any(row.identity != snapshot.identity for row in snapshot.probes):
                    self._lose_observation_reader()
                    return None
                self._observation_validated_snapshot = snapshot
            self._observation_pinned_identity = snapshot.identity
            self._observation_last_snapshot = snapshot
            identity_epoch = (snapshot.identity, snapshot.epoch)
            if self._observation_reader_lost:
                fence = self._observation_reader_fence
                recovery = snapshot.recovery_sequence
                if snapshot.reason is not None or recovery is None:
                    return replace(snapshot, trust_revision=self._observation_trust_revision)
                if fence is not None and fence[:2] == identity_epoch:
                    new = [row for row in snapshot.probes if row.sequence > fence[2]]
                    if snapshot.reason is not None or len(new) < 3:
                        return None
                    recovery = max(recovery or 0, new[2].sequence)
                self._observation_local_recovery = (identity_epoch, recovery)
                self._observation_reader_lost = False
                self._observation_reader_fence = None
                self._observation_hard_lost = False
            local = self._observation_local_recovery
            recovery = snapshot.recovery_sequence
            if local is not None and local[0] == identity_epoch and local[1] is not None:
                recovery = max(recovery or 0, local[1])
            if snapshot.trust_revision == self._observation_trust_revision and snapshot.recovery_sequence == recovery:
                return snapshot
            effective_key = (id(snapshot), self._observation_trust_revision, recovery)
            if effective_key != self._observation_effective_key:
                self._observation_effective_snapshot = replace(snapshot,
                    trust_revision=self._observation_trust_revision, recovery_sequence=recovery)
                self._observation_effective_key = effective_key
            return self._observation_effective_snapshot
        except Exception as exc:
            self._lose_observation_reader()
            if not getattr(self, "_observation_clock_reader_failed", False):
                self._observation_clock_reader_failed = True
                try:
                    safe_print("NativeObservationClock reader_warning=" + type(exc).__name__, flush=True)
                except Exception:
                    pass
            return None

    def observation_provenance(self):
        """历史 E 事实的硬身份；采样质量只影响新覆盖，不能改写已封闭的事实。"""
        identity = self._observation_pinned_identity
        return ((self._run_id, identity, self._observation_hard_revision,
                 self._device_clock_offset_s, self._first_action_anchor_s) if identity is not None else None)

    def _lose_observation_reader(self, *, hard=True):
        if hard and not self._observation_hard_lost:
            self._observation_hard_revision += 1
            self._observation_hard_lost = True
        if not getattr(self, '_observation_reader_lost', False):
            previous = getattr(self, '_observation_last_snapshot', None)
            self._observation_reader_fence = ((previous.identity, previous.epoch,
                previous.probes[-1].sequence if previous.probes else 0) if previous is not None else None)
            self._observation_trust_revision = getattr(self, '_observation_trust_revision', 0) + 1
            self._observation_reader_lost = True

    def execution_commit_snapshot(self):
        """保留 D/E/H 三种原始来源；消费者自行获取同 epoch 的双侧映射。"""
        return (() if getattr(self, "_execution_commit_disabled_reason", None)
            else getattr(self, "_execution_commits", ()))

    def _publish_execution_commit(self, device_s, actual_s, received_s, expected, *,
                                  input_start_device_s=None, input_start_cursor=None, commit_start_device_s=None,
                                  input_clock_key=None, input_provenance=None):
        input_start_s = None
        offset = self._device_clock_offset_s
        uncertainty_ms = self._clock_uncertainty_ms
        if (input_start_device_s is not None and math.isfinite(input_start_device_s)
                and commit_start_device_s is not None and math.isfinite(commit_start_device_s)
                and input_start_device_s <= commit_start_device_s <= device_s and type(input_start_cursor) is int
                and 0 < input_start_cursor < self._observed_commands
                and offset is not None and math.isfinite(offset) and self._clock_basis == 'probe-midpoint'
                and uncertainty_ms is not None and math.isfinite(uncertainty_ms) and 0 <= uncertainty_ms <= 1):
            input_start_s = input_start_device_s + offset
        input_key = input_clock_key
        current_key, current_provenance = self._input_observation_context()
        if input_key is None or (input_key, input_provenance) != (current_key, current_provenance):
            input_start_s = None
        commit = NativeExecutionCommit(self._run_id, self._observed_commands,
            device_s, actual_s, received_s, expected.chunk_sequence,
            tuple(int(row["action_token"]) for row in expected.receipts),
            actions=tuple(NativeExecutedAction(int(row['action_token']), float(row['planned_engine_s']),
                str(row.get('action_kind', '')), str(row.get('command', '')), bool(row.get('feedback_single_tap')),
                row.get('note_index'), row.get('original_due_s'), bool(row.get('intentional_random_great')),
                bool(row.get('feedback_identity_trusted')), bool(row.get('feedback_structural_single_tap')))
                for row in expected.receipts), device_input_start_s=input_start_device_s,
            input_start_execution_s=input_start_s, input_start_command_cursor=input_start_cursor,
            device_commit_start_s=commit_start_device_s, input_clock_key=input_key, input_provenance=input_provenance)
        if any(action.kind == 'up' or action.kind == 'flick' and action.command == 'm' for action in commit.actions):
            self._feedback_release_host_upper_s = received_s
        commit = replace(commit, last_release_host_upper_s=self._feedback_release_host_upper_s)
        chain = getattr(self, '_random_great_feedback_identity_chain', None)
        if chain is not None and not self._random_great_feedback_disabled_reason:
            try:
                # 起点覆盖事务内最早d/m/u，不能把c.end或单独c.start当成尚未输入的证明。
                uncertainty_s = JLOG_DEVICE_UNCERTAINTY_S + (uncertainty_ms / 1000 if input_start_s is not None else 0)
                chain.record_execution(expected.receipts, actual_s, uncertainty_s, start_s=input_start_s,
                                       clock_key=input_key, provenance=input_provenance)
            except Exception as exc:
                self._disable_feedback_tickets('executed-identity', exc)
        if getattr(self, '_random_great_feedback_enabled', False):
            if any(not action.feedback_identity_trusted for action in commit.actions
                   if action.kind in {'tap', 'flick', 'down', 'up'}):
                self._random_great_feedback_disabled_reason = 'untrusted-executed-identity'
        self._execution_commits = (*getattr(self, '_execution_commits', ()), commit)[-64:]

    def _observation_clock_ready(self, snapshot, now):
        # now可能是原图首次观察时刻；采样线程可在其后发布新probe，健康检查另取当前H。
        # 这不改图龄、receipt年龄或请求TTL，避免把合法新probe误判为未来时钟并抬fence。
        current_host = max(now, self._clock())
        ready = (snapshot is not None and snapshot.reason is None and snapshot.probes
                and 0 <= current_host - snapshot.probes[-1].host_receive_s <= snapshot.maximum_age_s
                and snapshot.trust_revision == self._observation_trust_revision
                and self._device_clock_offset_s is not None and math.isfinite(self._device_clock_offset_s))
        if ready:
            self._observation_ever_ready = True
        elif self._observation_ever_ready:
            # reader 的 None/异常已在读取入口提升硬 fence；本地三新样本等待也会返回 None。
            hard = snapshot is not None and snapshot.reason not in {
                None, 'warming', 'unqualified-probe', 'clock-discontinuity', 'high-rtt'}
            self._lose_observation_reader(hard=hard)
        return ready

    def _refresh_observation_views(self):
        """唯一 owner 发布冻结 view；只做有界缓存算术，不发 RPC、不读设备、不等待。"""
        if getattr(self, '_observation_mapping_disabled_reason', None):
            return
        try:
            now = self._clock()
            snapshot = self.observation_clock_snapshot()
            if not self._observation_clock_ready(snapshot, now):
                self._mapped_execution_commits = ()
                self._observation_refresh_key = None
                return
            raw_snapshot = self.execution_commit_snapshot()
            epoch = (snapshot.identity, snapshot.epoch, snapshot.trust_revision)
            probe_sequence = snapshot.probes[-1].sequence
            key = (snapshot.identity, snapshot.epoch, snapshot.trust_revision, probe_sequence,
                   raw_snapshot[-1].command_cursor if raw_snapshot else None)
            if self._observation_refresh_key == key:
                return
            if self._observation_refresh_epoch != epoch:
                self._observation_pending_attempts = {}
                self._observation_rejected_cursors = set()
                self._observation_refresh_epoch = epoch
            existing = {row.execution.command_cursor: row for row in self._mapped_execution_commits
                if row.observation_epoch == snapshot.epoch and row.clock_identity == snapshot.identity
                and row.trust_revision == snapshot.trust_revision}
            result = []
            attempts, rejected = {}, set()
            first_covered = next(row for row in snapshot.probes if row.sequence >= snapshot.recovery_sequence)
            for raw in raw_snapshot:
                if raw.run_id != self._run_id:
                    continue
                previous = existing.get(raw.command_cursor)
                if previous is not None:
                    if previous.execution != raw:
                        raise RuntimeError('conflicting Native observation commit cursor')
                    result.append(previous)
                    continue
                cursor = raw.command_cursor
                if cursor in self._observation_rejected_cursors:
                    rejected.add(cursor)
                    continue
                if self._observation_pending_attempts.get(cursor) == probe_sequence:
                    attempts[cursor] = probe_sequence
                    continue
                device_lower, device_upper = device_time_enclosure(raw.device_actual_s, raw.device_uncertainty_s)
                if device_lower < first_covered.device_send_s:
                    rejected.add(cursor)
                    continue
                if device_upper > snapshot.probes[-1].device_receive_s:
                    attempts[cursor] = probe_sequence
                    continue
                view = snapshot.commit_view(raw.device_actual_s, now_s=now,
                    execution_offset_s=self._device_clock_offset_s, device_uncertainty_s=raw.device_uncertainty_s)
                if view is not None:
                    lower, upper = view.device_to_host(raw.device_actual_s)
                    mapped = NativeMappedCommit(raw, lower, upper, view.epoch, view.identity.generation,
                                               view.identity, view.trust_revision)
                    if mapped.uncertainty_ms <= 1 and lower <= raw.received_host_s:
                        result.append(mapped)
                    else:
                        rejected.add(cursor)
                elif device_upper <= snapshot.probes[-1].device_receive_s:
                    # 右端已越过事件且本 epoch 无合法 bracket，未来点不能回填这个历史缺口。
                    rejected.add(cursor)
                else:
                    attempts[cursor] = probe_sequence
            self._mapped_execution_commits = tuple(result)
            self._observation_pending_attempts, self._observation_rejected_cursors = attempts, rejected
            self._observation_refresh_key = key
        except Exception as exc:
            self._observation_mapping_disabled_reason = type(exc).__name__
            self._mapped_execution_commits = ()
            try:
                safe_print('NativeObservationClock mapping_warning=' + type(exc).__name__, flush=True)
            except Exception:
                pass

    def mapped_execution_commit_snapshot(self, now=None):
        """纯只读缓存；当前时钟失信立即撤资格，但不将旧缓存改成新 epoch。"""
        now = self._clock() if now is None else now
        snapshot = self.observation_clock_snapshot()
        if not self._observation_clock_ready(snapshot, now):
            return ()
        result = tuple(row for row in self._mapped_execution_commits
            if row.observation_epoch == snapshot.epoch and row.clock_identity == snapshot.identity
            and row.trust_revision == snapshot.trust_revision)
        return result if snapshot.trust_revision == self._observation_trust_revision else ()

    def _mapped_feedback_inputs(self, now):
        mapped = {token: row for row in self.mapped_execution_commit_snapshot(now)
                  for token in row.execution.action_tokens}
        result = []
        for source in getattr(self, '_feedback_input_history', ()):
            row = mapped.get(source.action_token)
            if row is not None and row.execution.actual_execution_s == source.actual_s:
                result.append(replace(source, host_lower_s=row.host_lower_s, host_upper_s=row.host_upper_s,
                    observation_epoch=row.observation_epoch, observation_generation=row.observation_generation,
                    observation_identity=row.clock_identity, observation_trust_revision=row.trust_revision))
        return tuple(result)

    def _disable_feedback_tickets(self, stage, exc):
        if getattr(self, "_feedback_ticket_disabled_reason", None):
            return
        self._feedback_ticket_disabled_reason = f"{stage}:{type(exc).__name__}: {exc}"
        self._feedback_single_taps = None
        if getattr(self, "_random_great_identity_enabled", False):
            self._random_great_feedback_disabled_reason = self._feedback_ticket_disabled_reason
            safe_print("NativeFeedback disabled=" + self._feedback_ticket_disabled_reason, flush=True)
            return
        # 附加观察异常只撤销自己的未应用请求，不能中断已发布输入或视觉来源。
        try:
            self.revoke_future_phase("ticket-observer-error")
        except Exception:
            pass
        safe_print("NativeFeedback disabled=" + self._feedback_ticket_disabled_reason, flush=True)

    def _feedback_ticket_report(self):
        tickets = getattr(self, "_feedback_tickets", None)
        if tickets is None:
            return {}
        try:
            return tickets.report()
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            if not getattr(self, "_feedback_ticket_report_error", None):
                safe_print("NativeFeedback report_warning=" + reason, flush=True)
            self._feedback_ticket_report_error = reason
            return {"report_error": reason}

    def feedback_input_snapshot(self, request_s: float, now: float) -> NativeFeedbackInput | None:
        """仅取截图开始前已执行的最近 DOWN；缺证据时不借用 latest 状态兜底。"""
        if getattr(self, '_native_clock_trial', False):
            if not math.isfinite(request_s) or not math.isfinite(now) or not self.feedback_input_eligible(now):
                return None
            return next((source for source in reversed(self._mapped_feedback_inputs(now))
                if source.host_upper_s <= request_s and 0 <= now - source.host_lower_s <= .6), None)
        uncertainty = self._clock_uncertainty_ms
        if (self._clock_basis != "probe-midpoint" or uncertainty is None
                or not math.isfinite(uncertainty) or not 0 <= uncertainty <= 1.0
                or not math.isfinite(request_s)
                or not math.isfinite(now) or not self.feedback_input_eligible(now)):
            return None
        history = getattr(self, "_feedback_input_history", ())
        for source in reversed(history):
            uncertainty = source.clock_uncertainty_ms
            if (source.run_id != self._run_id or uncertainty is None
                    or not math.isfinite(uncertainty) or not 0 <= uncertainty <= 1.0):
                continue
            bound = uncertainty / 1000.0
            if source.actual_s + bound > request_s:
                continue
            if 0 <= now - (source.actual_s - bound) <= .6:
                return source
        return None

    def phase_status_snapshot(self) -> NativePhaseStatus:
        """纯缓存读取；没有锁等待、设备调用或并发 deque 遍历。"""
        status = getattr(self, "_phase_status", NativePhaseStatus(str(getattr(self, "_run_id", "unknown"))))
        if getattr(self, '_native_clock_trial', False):
            now = self._clock()
            source = next((item for item in reversed(self._mapped_feedback_inputs(now))
                if item.host_upper_s <= now and 0 <= now - item.host_lower_s <= .6), None)
            return replace(status, transient_planned_s=source.planned_s if source else None,
                transient_actual_s=source.actual_s if source else None,
                transient_action_token=source.action_token if source else None,
                transient_chunk_sequence=source.chunk_sequence if source else None,
                transient_host_lower_s=source.host_lower_s if source else None,
                transient_host_upper_s=source.host_upper_s if source else None,
                transient_clock_epoch=source.observation_epoch if source else None,
                transient_clock_generation=source.observation_generation if source else None,
                transient_clock_identity=source.observation_identity if source else None,
                transient_trust_revision=source.observation_trust_revision if source else None)
        planned, actual, token, chunk = getattr(self, "_feedback_transient_snapshot", (None, None, None, None))
        return replace(status, transient_planned_s=planned, transient_actual_s=actual,
                       transient_action_token=token, transient_chunk_sequence=chunk)

    def phase_effect_snapshot(self):
        """最近一次实际应用及补齐后的效果边界，不被后续请求终态覆盖。"""
        return getattr(self, "_phase_last_applied_status", None)

    def _publish_phase_status(self, status: NativePhaseStatus, event: str, **details) -> None:
        # 方向回执的 revision 不因独立到达的输入回执变化，避免 waiting 状态刷屏。
        status = replace(status, transient_planned_s=None, transient_actual_s=None,
                         transient_action_token=None, transient_chunk_sequence=None,
                         transient_host_lower_s=None, transient_host_upper_s=None,
                         transient_clock_epoch=None, transient_clock_generation=None, transient_clock_identity=None,
                         transient_trust_revision=None)
        current = getattr(self, "_phase_status", None)
        if current is not None and replace(status, event_cursor=current.event_cursor) == current:
            return
        cursor = (current.event_cursor if current is not None else 0) + 1
        self._phase_status = replace(status, event_cursor=cursor)
        if status.state == "applied":
            self._phase_last_applied_status = self._phase_status
            if getattr(self, '_native_clock_trial', False) and not getattr(self, '_phase_applied_history_disabled_reason', None):
                try:
                    self._publish_phase_effect_history(self._phase_status)
                except Exception as exc:
                    self._phase_applied_history_disabled_reason = type(exc).__name__
                    self._phase_applied_history = ()
                    try:
                        safe_print('NativePhaseBudget history_warning=' + type(exc).__name__, flush=True)
                    except Exception:
                        pass
        if not hasattr(self, "_phase_events"):
            self._phase_events = deque(maxlen=128)
        self._phase_events.append({"event": event, "sequence": status.request_sequence,
                                   "owner": status.owner,
                                   "event_cursor": cursor, "state": status.state,
                                   "observed_s": status.original_observed_s,
                                   "delta_ms": status.delta_ms,
                                   "cumulative_phase_ms": status.cumulative_phase_ms,
                                   "first_adjusted_due_s": status.first_adjusted_due_s,
                                   "first_affected_chunk_sequence": status.first_affected_chunk_sequence,
                                   "first_affected_action_token": status.first_affected_action_token,
                                   **details})

    def set_visual_phase_guard(self, active: bool) -> None:
        """可信视觉目标独占请求；旧反馈仍可观测，但不能叠加相位。"""
        requested = bool(active)
        if requested != getattr(self, "_visual_phase_guard_requested", getattr(self, "_visual_phase_guard", False)):
            self._visual_phase_guard_requested = requested
            self._visual_phase_guard_epoch = getattr(self, "_visual_phase_guard_epoch", 0) + 1
        # intent 立即拒绝新请求；effective 与真实 apply 在同一把锁内线性化。
        # 已接受槽位保留原 owner 与 TTL；视觉声明不能撤销另一来源的合法请求。
        if not self._phase_lock.acquire(False):
            return
        try:
            self._sync_visual_phase_guard_locked()
        finally:
            self._phase_lock.release()

    def _publish_phase_effect_history(self, status):
        key = status.run_id, status.owner, status.request_sequence
        history = getattr(self, '_phase_applied_history', ())
        if any((row.run_id, row.owner, row.request_sequence) == key for row in history):
            self._phase_applied_history = tuple(status if (row.run_id, row.owner, row.request_sequence) == key
                                               else row for row in history)
        else:
            self._phase_applied_history = (*history, status)[-64:]

    def phase_effect_history_snapshot(self):
        """只读真实应用及边界补齐回执；缺历史时不能猜测共享预算。"""
        return None if getattr(self, '_phase_applied_history_disabled_reason', None) else getattr(
            self, '_phase_applied_history', ())

    def phase_effect_watermark(self):
        effect = self.phase_effect_snapshot()
        return (self.phase_owner_cumulative('feedback'), self.phase_owner_cumulative('game-clock'),
                (effect.run_id, effect.owner, effect.request_sequence) if effect is not None else None)

    def _visual_qualification_ready(self, qualification, snapshot, now):
        return (isinstance(qualification, tuple) and len(qualification) == 4
            and type(qualification[0]) in {int, float} and math.isfinite(qualification[0])
            and now <= qualification[0] <= now + .5
            and snapshot is not None and qualification[1] == (snapshot.identity, snapshot.epoch, snapshot.trust_revision)
            and qualification[2] == self.observation_provenance()
            and qualification[3] == self.phase_effect_watermark())

    def refresh_visual_phase_qualification(self, sequence, qualification):
        """同一意图只更新新三帧执行资格；序号、原始 H 和两秒终点不可续租。"""
        if not self._phase_lock.acquire(False):
            return False
        try:
            status = self.phase_status_snapshot()
            now = self._clock()
            if (self._phase_closed or self._phase_slot is None or self._phase_slot[1] != sequence
                    or status.owner != 'game-clock' or status.request_sequence != sequence
                    or now > self._phase_slot[4]):
                return False
            if qualification is None:
                self._phase_slot_visual_qualification = None
                return True
            snapshot = self.observation_clock_snapshot()
            if (not self._observation_clock_ready(snapshot, now)
                    or self._phase_observation_qualification(now) != 'ready'
                    or not self._visual_qualification_ready(qualification, snapshot, now)):
                return False
            self._phase_slot_visual_qualification = qualification
            return True
        finally:
            self._phase_lock.release()

    def _sync_visual_phase_guard_locked(self):
        self._visual_phase_guard = bool(getattr(self, "_visual_phase_guard_requested",
                                              getattr(self, "_visual_phase_guard", False)))

    def phase_owner_cumulative(self, owner: str) -> float:
        """读取 owner 已应用增量；未知窗口内其他来源的修正不会被视觉归还。"""
        return float(getattr(self, "_phase_owner_totals", {}).get(owner, 0.0))

    def visual_refresh_observation_context(self, clock_snapshot=None):
        """刷新原图封存的硬时钟/相位上下文；请求方必须原样携回，不能换成当前值。"""
        snapshot = self.observation_clock_snapshot() if clock_snapshot is None else clock_snapshot
        if snapshot is None:
            return None
        status, effect = self.phase_status_snapshot(), self.phase_effect_snapshot()
        return self._visual_refresh_context_from(snapshot, status, effect, self.observation_provenance(),
            getattr(self, '_visual_phase_guard_epoch', 0))

    @staticmethod
    def _visual_refresh_context_from(snapshot, status, effect, provenance, guard_epoch):
        effect_key = None if effect is None else (effect.request_sequence, effect.event_cursor,
            effect.first_adjusted_due_s, effect.first_affected_chunk_sequence, effect.first_affected_action_token)
        return (snapshot.identity, snapshot.epoch, snapshot.trust_revision,
            provenance, status.event_cursor, status.cumulative_phase_ms, effect_key, guard_epoch)

    def request_future_phase(self, delta_ms: float, observed_s: float, *, owner: str = "feedback",
                             expected_owner_totals=None, visual_qualification=None,
                             expected_observation_context=None, ordinary_action_tokens=None) -> bool:
        """非阻塞单槽请求，不等待 owner，也不触碰 C++ 会话。"""
        self._phase_request_rejection_reason = None
        stop = getattr(self, '_native_input_stop_requested', None)
        if stop is not None and stop.is_set():
            self._phase_request_rejection_reason = "stopped"
            return False
        if not self.life_feedback_enabled:
            self._phase_request_rejection_reason = "disabled"
            return False
        if owner == 'feedback' and getattr(self, '_random_great_judgement_suppressed', False):
            self._phase_request_rejection_reason = 'random-judgement-feedback-disabled'
            return False
        if not self._phase_lock.acquire(False):
            self._phase_request_rejection_reason = "owner-lock-busy"
            return False
        try:
            if expected_observation_context is not None and not getattr(self, '_native_clock_trial', False):
                self._phase_request_rejection_reason = 'observation-context-unavailable'
                return False
            if owner not in {"feedback", "game-clock"}:
                self._phase_request_rejection_reason = "invalid-owner"
                return False
            requested_guard = bool(getattr(self, "_visual_phase_guard_requested", getattr(self, "_visual_phase_guard", False)))
            if owner == "feedback" and requested_guard:
                self._phase_request_rejection_reason = "visual-owner-active"
                return False
            if owner == "game-clock" and not requested_guard:
                self._phase_request_rejection_reason = "visual-owner-inactive"
                return False
            if owner == 'game-clock' and getattr(self, '_native_clock_trial', False):
                actual_totals = (self.phase_owner_cumulative('feedback'), self.phase_owner_cumulative('game-clock'))
                if expected_owner_totals != actual_totals:
                    self._phase_request_rejection_reason = 'shared-budget-changed-or-unavailable'
                    return False
            if self._phase_closed or self._state != "running" or self._phase_slot is not None:
                self._phase_request_rejection_reason = "closed-not-running-or-slot-busy"
                return False
            # 普通单键只接受三张实际执行票；大步仍经过同一 owner、触点及未来切片门。
            allowed_steps = {-15.0, 15.0}
            simple_request = ordinary_action_tokens is not None
            if simple_request:
                if (owner != 'feedback' or not getattr(self, '_simple_single_tap_feedback', False)
                        or len(ordinary_action_tokens) != 3 or len(set(ordinary_action_tokens)) != 3):
                    self._phase_request_rejection_reason = 'ordinary-single-tap-identity-untrusted'
                    return False
                tickets = getattr(self, '_feedback_tickets', None)
                issued = {token for row in getattr(tickets, 'events', ()) if row.get('event') == 'ticket-created'
                          for token in row.get('action_tokens', ())}
                if not set(ordinary_action_tokens) <= issued:
                    self._phase_request_rejection_reason = 'ordinary-single-tap-not-executed'
                    return False
                capability = getattr(self._session, 'supports_post_random_display_large_step', None)
                if not callable(capability) or capability() is not True:
                    self._phase_request_rejection_reason = 'ordinary-single-tap-large-step-unavailable'
                    return False
                initial_step = getattr(self, '_life_feedback_initial_step_ms', DEFAULT_FEEDBACK_INITIAL_STEP_MS)
                allowed_steps = {-initial_step, -30., 30., initial_step}
                if delta_ms not in allowed_steps:
                    self._phase_request_rejection_reason = "invalid-request"
                    return False
                if delta_ms in {-45., 45.}:
                    capability = getattr(self._session, 'supports_ordinary_single_tap_45ms', None)
                    if not callable(capability) or capability() is not True:
                        self._phase_request_rejection_reason = 'ordinary-single-tap-45ms-unavailable'
                        return False
                elif delta_ms not in {-30., 30.}:
                    capability = getattr(self._session, 'supports_ordinary_single_tap_step_range', None)
                    if not callable(capability) or capability() is not True:
                        self._phase_request_rejection_reason = 'ordinary-single-tap-step-range-unavailable'
                        return False
            if delta_ms not in allowed_steps or not math.isfinite(observed_s):
                self._phase_request_rejection_reason = "invalid-request"
                return False
            if getattr(self, '_native_clock_trial', False):
                clock_snapshot = self.observation_clock_snapshot()
                if not self._observation_clock_ready(clock_snapshot, self._clock()):
                    self._phase_request_rejection_reason = 'observation-clock-unavailable'
                    return False
                # 与占槽在同一phase锁内比较；旧pulse不能在外来apply/换epoch后被重新贴新凭据。
                if (expected_observation_context is not None
                        and expected_observation_context != self.visual_refresh_observation_context(clock_snapshot)):
                    self._phase_request_rejection_reason = 'observation-context-changed'
                    return False
                self._phase_slot_observation_epoch = (clock_snapshot.identity, clock_snapshot.epoch, clock_snapshot.trust_revision)
                self._phase_slot_provenance = self.observation_provenance()
                self._phase_slot_owner_totals = (self.phase_owner_cumulative('feedback'),
                                                 self.phase_owner_cumulative('game-clock'))
                self._phase_slot_effect_watermark = self.phase_effect_watermark()
                if owner == 'game-clock' and not self._visual_qualification_ready(
                        visual_qualification, clock_snapshot, self._clock()):
                    self._phase_request_rejection_reason = 'visual-execution-evidence-unavailable'
                    return False
                self._phase_slot_visual_qualification = visual_qualification
            self._phase_sequence += 1
            self._phase_slot = (self._run_id, self._phase_sequence, observed_s,
                                delta_ms, observed_s + 2.0)
            self._publish_phase_status(NativePhaseStatus(
                self._run_id, self._phase_sequence, state="requested", delta_ms=delta_ms,
                original_observed_s=observed_s,
                owner=owner,
                owner_cumulative_phase_ms=self.phase_owner_cumulative(owner),
                cumulative_phase_ms=self.phase_status_snapshot().cumulative_phase_ms,
                feedback_source='ordinary-single-tap' if simple_request else None,
            ), "requested")
            return True
        finally:
            self._phase_lock.release()

    def _pending_phase_publish_cap(self) -> float | None:
        if not getattr(self, '_native_clock_trial', False):
            return None
        with self._phase_lock:
            candidate = self._phase_slot
            now = self._clock()
            if (candidate is None or self._phase_closed or self._session_state != 'running'
                    or candidate[0] != self._run_id or not candidate[2] <= now <= candidate[4]
                    or self.phase_status_snapshot().state != 'waiting-touch-boundary'
                    or self._phase_observation_qualification(now) != 'ready'):
                return None
            # 提示只缩短当前未发布窗口；应用仍在publish返回后走原完整门禁。
            hint = self._compiler.pending_up_boundary_s()
            return hint if hint is not None and math.isfinite(hint) else None

    def _consume_phase_candidate(self) -> None:
        if not getattr(self, "life_feedback_enabled", False):
            return
        with self._phase_lock:
            self._sync_visual_phase_guard_locked()
            candidate = self._phase_slot
            if candidate is None:
                return
            run_id, sequence, observed_s, delta_ms, expiry_s = candidate
            now = self._clock()
            observation_state = self._phase_observation_qualification(now) if getattr(
                self, '_native_clock_trial', False) else 'ready'
            reason = None
            if self._phase_closed or self._session_state != "running":
                reason = "stopped"
            elif sequence <= getattr(self, "_phase_invalidated_sequence", 0):
                reason = "invalidated-window"
            elif (run_id, self.phase_status_snapshot().owner, sequence) in getattr(
                    self, '_phase_invalidated_requests', ()):
                reason = 'invalidated-window'
            elif run_id != self._run_id:
                reason = "stale-run"
            elif observation_state == 'hard-invalid':
                reason = 'observation-hard-fence-changed'
            elif observation_state == 'effect-changed':
                reason = 'phase-effect-changed'
            elif now > expiry_s or now < observed_s:
                reason = "expired"
            elif observation_state == 'quality-pending':
                self._publish_phase_status(replace(self.phase_status_snapshot(), state='waiting-execution-receipts'),
                                           'waiting-observation-clock', applied_s=now)
                return
            elif (getattr(self, '_native_clock_trial', False)
                    and self.phase_status_snapshot().owner == 'game-clock'
                    and not self._visual_qualification_ready(getattr(self, '_phase_slot_visual_qualification', None),
                        self.observation_clock_snapshot(), now)):
                self._publish_phase_status(replace(self.phase_status_snapshot(), state='waiting-execution-receipts'),
                                           'waiting-visual-evidence', applied_s=now)
                return
            elif not self._compiler.phase_boundary_safe():
                # HOLD 或隐式 FLICK 尚未完成时保留候选，正常补粮不能被阻断。
                self._publish_phase_status(replace(self.phase_status_snapshot(), state="waiting-touch-boundary"),
                                           "waiting-touch-boundary", applied_s=now)
                return
            else:
                # 稀疏谱面允许跨 1.5 秒收集，但整个时钟误差区间须落在窗口内。
                owner = self.phase_status_snapshot().owner
                # 判定反馈独立提供方向证据；视觉锁相仍要求更精确的执行时钟。
                maximum_clock_uncertainty_ms = 20.0 if owner == "feedback" else 1.0
                recent, tail_age = self._phase_receipt_window(now, maximum_clock_uncertainty_ms)
                absolute_median = median([row[2] for row in recent.values()]) if recent else None
                uncertainty = self._clock_uncertainty_ms
                failed_checks = []
                if (self._clock_basis != "probe-midpoint" or uncertainty is None
                    or not math.isfinite(uncertainty) or not 0 <= uncertainty <= maximum_clock_uncertainty_ms):
                    failed_checks.append("clock-untrusted")
                if any(len(row) != 6 or row[5] is None
                       or not all(math.isfinite(value) for value in (row[1], row[2], row[3], row[5]))
                       or not 0 <= row[5] <= maximum_clock_uncertainty_ms for row in self._phase_receipts):
                    failed_checks.append("invalid-receipt-data")
                if absolute_median is not None and absolute_median > 40.0:
                    failed_checks.append("high-execution-residual")
                if len(recent) < 3:
                    failed_checks.append("insufficient-commits")
                if tail_age is None or tail_age > .5:
                    failed_checks.append("stale-last-commit")
                diagnostic = {"observed_s": now, "request_sequence": sequence, "owner": owner,
                    "window_seconds": 1.5, "unique_commits": len(recent), "tail_age_s": tail_age,
                    "last_commit_age_s": tail_age,
                    "failed_checks": failed_checks,
                    "thresholds": {"minimum_commits": 3, "maximum_last_commit_age_s": .5,
                                   "maximum_abs_residual_ms": 40.0,
                                   "maximum_clock_uncertainty_ms": maximum_clock_uncertainty_ms},
                    "abs_execution_residual_median_ms": absolute_median,
                    "signed_execution_residual_median_ms": median([row[3] for row in recent.values()]) if recent else None,
                    "clock_uncertainty_ms": self._clock_uncertainty_ms}
                diagnostic['freshness_clock_domain'] = 'host-perf-counter-interval' if getattr(
                    self, '_native_clock_trial', False) else 'frozen-execution-legacy'
                if not hasattr(self, "_phase_receipt_diagnostics"):
                    self._phase_receipt_diagnostics = deque(maxlen=128)
                previous = self._phase_receipt_diagnostics[-1] if self._phase_receipt_diagnostics else None
                # 等待不阻塞正常补粮；相同失败最多每50ms保留一次诊断。
                if (previous is None or previous.get("request_sequence") != sequence
                    or previous.get("failed_checks") != failed_checks
                    or now - previous["observed_s"] >= .05):
                    if len(self._phase_receipt_diagnostics) == self._phase_receipt_diagnostics.maxlen:
                        self._phase_receipt_diagnostics_dropped = getattr(self, "_phase_receipt_diagnostics_dropped", 0) + 1
                    self._phase_receipt_diagnostics.append(diagnostic)
                hard_checks = {"clock-untrusted", "invalid-receipt-data", "high-execution-residual"}
                if hard_checks.intersection(failed_checks):
                    reason = "untrusted-execution-receipts"
                elif failed_checks:
                    self._publish_phase_status(replace(self.phase_status_snapshot(), state="waiting-execution-receipts"),
                                               "waiting-execution-receipts", applied_s=now)
                    return
                else:
                    contact_available_s = self._compiler.contact_available_s()
                    self._sync_visual_phase_guard_locked()

                    if self._phase_slot is None:
                        return
                    if (self.phase_status_snapshot().feedback_source == 'ordinary-single-tap'
                            and abs(delta_ms) in {30., getattr(
                                self, '_life_feedback_initial_step_ms', DEFAULT_FEEDBACK_INITIAL_STEP_MS)}):
                        reason = str(self._session.apply_future_phase(delta_ms, contact_available_s, post_random_display_large_step=True))
                    else:
                        reason = str(self._session.apply_future_phase(delta_ms, contact_available_s))
                    if reason == "unsafe-gap":
                        self._sync_visual_phase_guard_locked()
                        if self._phase_slot is None:
                            return
                        self._publish_phase_status(replace(self.phase_status_snapshot(), state="waiting-gap"),
                                                   "waiting-gap", applied_s=now)
                        return
            self._phase_slot = None
            event = {"event": reason, "sequence": sequence,
                                       "applied_s": now, "delta_ms": delta_ms,
                                       "cumulative_phase_ms": float(getattr(
                                           self._session, "future_phase_offset_ms", 0.0))}
            state = reason if reason in {"applied", "expired", "stopped"} else "rejected"
            owner = self.phase_status_snapshot().owner
            if reason == "applied":
                if not hasattr(self, "_phase_owner_totals"):
                    self._phase_owner_totals = {}
                self._phase_owner_totals[owner] = self.phase_owner_cumulative(owner) + delta_ms
            self._publish_phase_status(replace(self.phase_status_snapshot(), state=state,
                                       terminal_reason=None if reason == "applied" else reason,
                                       applied_host_s=now if reason == 'applied' else None,
                                       owner_cumulative_phase_ms=self.phase_owner_cumulative(owner),
                                       cumulative_phase_ms=event["cumulative_phase_ms"]), reason, applied_s=now)
            # 原报告继续持有同一事件，由首个受影响切片补齐效果边界。
            if reason == "applied":
                self._phase_applied_pending = self._phase_events[-1]
            self._sync_visual_phase_guard_locked()

    def _phase_observation_epoch_matches(self, now):
        return self._phase_observation_qualification(now) == 'ready'

    def _phase_observation_qualification(self, now):
        snapshot = self.observation_clock_snapshot()
        ready = self._observation_clock_ready(snapshot, now)
        if getattr(self, '_phase_slot_provenance', None) != self.observation_provenance():
            return 'hard-invalid'
        if getattr(self, '_phase_slot_owner_totals', None) != (
                self.phase_owner_cumulative('feedback'), self.phase_owner_cumulative('game-clock')):
            return 'effect-changed'
        if getattr(self, '_phase_slot_effect_watermark', None) != self.phase_effect_watermark():
            return 'effect-changed'
        return 'ready' if ready else 'quality-pending'

    def _phase_receipt_window(self, now, maximum_clock_uncertainty_ms=1.0):
        valid = [row for row in self._phase_receipts if len(row) == 6 and row[5] is not None
                 and math.isfinite(row[5]) and 0 <= row[5] <= maximum_clock_uncertainty_ms]
        if getattr(self, '_native_clock_trial', False):
            mapped = {row.execution.command_cursor: row for row in self.mapped_execution_commit_snapshot(now)}
            recent = {row[0]: row for row in valid if row[0] in mapped
                and now - 1.5 <= mapped[row[0]].host_lower_s and mapped[row[0]].host_upper_s <= now}
            age = min((now - mapped[cursor].host_lower_s for cursor in recent), default=None)
        else:
            recent = {row[0]: row for row in valid if now - 1.5 <= row[1] - row[5] / 1000
                      and row[1] + row[5] / 1000 <= now}
            age = min((now - (row[1] - row[5] / 1000) for row in recent.values()), default=None)
        return recent, age

    def revoke_future_phase(self, reason: str, *, owner: str = "feedback", expected_sequence=None) -> None:
        status = self.phase_status_snapshot()
        if status.owner != owner or expected_sequence is not None and status.request_sequence != expected_sequence:
            return
        # 标量失效标记不等待 owner；即使锁正在使用，下一次消费也会拒绝旧候选。
        if getattr(self, '_native_clock_trial', False):
            request = status.run_id, owner, status.request_sequence
            self._phase_invalidated_requests = (*getattr(self, '_phase_invalidated_requests', ()), request)[-64:]
        else:
            self._phase_invalidated_sequence = self._phase_sequence
        if not self._phase_lock.acquire(False):
            return
        try:
            latest = self.phase_status_snapshot()
            if (self._phase_slot is not None and (not getattr(self, '_native_clock_trial', False)
                    or (latest.run_id, latest.owner, latest.request_sequence) ==
                       (status.run_id, owner, status.request_sequence))):
                self._phase_slot = None
                self._publish_phase_status(replace(self.phase_status_snapshot(), state="revoked", terminal_reason=reason),
                                           "revoked", reason=reason)
        finally:
            self._phase_lock.release()

    def stop(self) -> None:
        if getattr(self, '_native_clock_trial', False):
            with self._native_stop_lifecycle_lock:
                if self._native_stop_started:
                    return
                self._native_stop_started = True
                self._native_input_stop_requested.set()
        try:
            self._stop_input()
        finally:
            if getattr(self, '_native_clock_trial', False):
                # gate只表示输入stop尝试终态，绝不表示UP/reset或claim已确认成功。
                try:
                    self._stop_native_clock_observer()
                except Exception as exc:
                    # 附加观察器故障不能覆盖输入首因，也不能跳过所有权收束。
                    self._native_ownership_warning = 'observer-stop:' + type(exc).__name__
                finally:
                    self._native_observer_cleanup_allowed.set()
                if self._native_ownership_finisher is None:
                    try:
                        self._native_ownership_finisher = threading.Thread(target=self._finish_native_ownership,
                            name='native-claim-finish', daemon=True)
                        self._native_ownership_finisher.start()
                    except Exception as exc:
                        self._native_ownership_warning = 'claim-finisher-start:' + type(exc).__name__
                    if self._borrowed_device_lease is None and (
                        self._release_confirmed is True
                        or getattr(self, "_native_startup_rollback_status", None) == "confirmed"
                    ):
                        self.wait_native_cleanup(3.2)

    def _stop_input(self) -> None:
        """在 1s 硬预算内取消生产并取得完整 UP/commit/reset 协议证据。"""
        # 停止先封闭请求与应用入口；之后任何在途采样都只能被拒绝。
        if hasattr(self, "_phase_lock"):
            with self._phase_lock:
                self._phase_closed = True
                self._phase_slot = None
                self._publish_phase_status(replace(self.phase_status_snapshot(), state="stopped", terminal_reason="stopped"),
                                           "stopped")
        stop_started = time.monotonic()
        release_deadline = stop_started + 1.000
        release_errors: list[str] = []

        def remaining() -> float:
            return max(0.0, release_deadline - time.monotonic())

        # 先封闭启动提交窗口。即使准备线程卡在 ADB，恢复后也只能自清理，
        # 不能在本方法返回后重新连接或发布 probe。
        start_cancel_synchronized = self._cancel_device_start(
            min(0.02, remaining())
        )
        self._stop_native_clock_observer()
        if not start_cancel_synchronized:
            release_errors.append("minitouch 启动提交未在释放预算内同步")
        owner = self._publisher_thread
        if (
            owner is not None
            and owner.is_alive()
            and self._final_chunk_published
            and self._expected_commands
            and self._game_terminal_reason == "已识别演奏结束并进入结算"
        ):
            # 正常结算时给异步日志线程一个很短的排空窗口；超过窗口仍按
            # 取消路径释放，整条 stop 路径继续受 1s 门槛约束。
            self._observation_complete.wait(timeout=min(0.10, remaining()))
        session_cancel_required = self._session_state not in {
            "finished", "cancelled", "failed"
        }
        if owner is not None and owner.is_alive() and session_cancel_required:
            try:
                timeout_s = min(0.08, remaining())
                if timeout_s <= 0:
                    raise RuntimeError("stop 释放预算在 cancel 前已耗尽")
                self._submit_session(
                    "cancel", "engine-stop", timeout_s=timeout_s
                )
            except Exception as exc:  # noqa: BLE001 - 仍需继续释放设备
                self._publish_error = f"cancel {type(exc).__name__}: {exc}"

        device_thread = self._device_thread
        # 释放批次可能排在最长 750ms 队列后；本轮完整序列确认之前
        # 保留 owner、socket 与日志线程；否则 C++ 会话无法从 cancelling
        # 转到 cancelled，也无法证明设备执行了本轮完整释放协议。
        device_release_ok = self._stop_device_with_budget(remaining())

        # 不用一次 poll 周期猜测 owner 是否已经推进；必须把确认命令交给
        # 唯一 owner，并等它返回 C++ 的终态后才能提交 shutdown。
        session_cancel_confirmed = not session_cancel_required
        if session_cancel_required:
            if owner is None or not owner.is_alive():
                release_errors.append(
                    "PlaybackSession owner 已退出，无法确认 cancelled"
                )
            else:
                try:
                    timeout_s = remaining()
                    if timeout_s <= 0:
                        raise RuntimeError("reset ACK 后已无会话确认预算")
                    confirmed_state = self._state_name(
                        self._submit_session(
                            "acknowledge_reset", timeout_s=timeout_s
                        )
                    )
                    session_cancel_confirmed = confirmed_state == "cancelled"
                    if not session_cancel_confirmed:
                        release_errors.append(
                            "PlaybackSession reset ACK 后未进入 cancelled："
                            f"state={confirmed_state}"
                        )
                except Exception as exc:  # noqa: BLE001 - 仍需关闭 owner
                    release_errors.append(
                        "PlaybackSession cancelled 确认失败："
                        f"{type(exc).__name__}: {exc}"
                    )
        if owner is not None and owner.is_alive():
            response: queue.Queue[object] = queue.Queue(maxsize=1)
            self._owner_commands.put(("shutdown", (), response))
            try:
                timeout_s = min(0.02, remaining())
                if timeout_s > 0:
                    response.get(timeout=timeout_s)
            except queue.Empty:
                pass
            owner.join(timeout=remaining())
        owner_stopped = owner is None or not owner.is_alive()
        if not owner_stopped:
            release_errors.append("publisher owner 未在 1000ms 停止预算内退出")

        device_diagnostics = getattr(self._device, "release_diagnostics", None)
        if callable(device_diagnostics):
            device_diagnostics = device_diagnostics()
        try:
            self._release_diagnostics = dict(device_diagnostics)
        except (TypeError, ValueError):
            # 注入的测试设备没有设备级诊断；真实 NativeMinitouchDevice 必须提供。
            self._release_diagnostics = {
                "reset_requested": None,
                "reset_sent": None,
                "reset_executed": bool(device_release_ok),
                "reset_execution_latency_ms": None,
                "release_proof": (
                    "injected-device-release" if device_release_ok else None
                ),
                "forced_kill_used": False,
                "release_scope": "injected-device-release",
            }
        if not isinstance(self._device, NativeMinitouchDevice) and "release_scope" not in self._release_diagnostics:
            self._release_diagnostics["release_scope"] = "injected-device-release"
        sequence_required = (
            self._release_diagnostics.get("release_scope") == "minitouch-protocol-and-cleanup"
            and self._release_diagnostics.get("release_proof") != "no-touch-possible-and-cleanup"
        )
        sequence_ok = not sequence_required or (
            self._release_diagnostics.get("reset_sent") is True
            and self._release_diagnostics.get("reset_executed") is True
            and self._release_diagnostics.get("release_sequence_confirmed") is True
        )
        if not sequence_ok:
            release_errors.append("本轮完整 UP/commit/reset 释放协议未确认")
        device_cleanup_detail = str(
            getattr(self._device, "last_release_error", None) or ""
        ) or None
        if not device_release_ok:
            release_errors.append(
                device_cleanup_detail or "设备端 minitouch 释放未确认"
            )
        elif device_cleanup_detail is not None:
            # forward 泄漏不推翻触点释放证据，但必须进入报告供下一局诊断。
            self._cleanup_warning = device_cleanup_detail
        if device_thread is not None and device_thread.is_alive():
            device_thread.join(timeout=min(0.05, remaining()))
        if device_thread is not None and device_thread.is_alive():
            release_errors.append("minitouch 准备线程未在释放预算内退出")

        self._release_latency_ms = (time.monotonic() - stop_started) * 1000.0
        if self._release_latency_ms > 1000.0:
            release_errors.append(
                f"释放耗时 {self._release_latency_ms:.3f}ms 超过 1000ms"
            )
        self._release_confirmed = bool(
            device_release_ok
            and sequence_ok
            and start_cancel_synchronized
            and session_cancel_confirmed
            and owner_stopped
            and not (device_thread is not None and device_thread.is_alive())
            and self._release_latency_ms <= 1000.0
        )
        self._release_error = "; ".join(release_errors) or None
        fatal_error = bool(
            self._publisher_error
            or self._publish_error
            or self._device_error
            or self._observation_error
            or not self._release_confirmed
            or self._session_state == "failed"
        )
        if self._session_state == "finished" and not fatal_error:
            self._state = "finished"
        elif fatal_error:
            self._state = "failed"
        elif self._state != "failed":
            self._state = "cancelled"
        report = self.report()
        if self._release_confirmed is not True:
            # 一次性收尾摘要让缺发送、缺尾与解析拒绝可区分；诊断异常不改变释放结论。
            try:
                release_summary = {key: self._release_diagnostics.get(key) for key in (
                    'release_receipt_status', 'reset_requested', 'reset_sent',
                    'release_matched_commands', 'release_expected_commands', 'release_sequence_error',
                    'release_rejection_detail', 'release_failure_cursor', 'release_reader_error',
                    'release_log_tail_pending', 'release_pending_log_batches', 'release_wait_budget_ms',
                    'release_send_elapsed_ms')}
                release_summary.update(run_id=self._run_id, device_cleanup_confirmed=device_release_ok,
                    session_cancel_confirmed=session_cancel_confirmed, owner_stopped=owner_stopped,
                    stop_latency_ms=self._release_latency_ms)
                safe_print('NativeMinitouch release_status ' + json.dumps(release_summary, ensure_ascii=False), flush=True)
            except Exception:
                pass
        print(
            "NativeMinitouch session_stats "
            f"run_id={self._run_id} state={self._state} "
            f"planned={report['planned']} sent={report['sent']} "
            f"executed={report['executed']} chunks={report['chunks']} "
            f"executed_observed={str(bool(report['executed_observation_complete'])).lower()} "
            f"underflows={report['underflows']} "
            f"release_confirmed={str(bool(report['release_confirmed'])).lower()} "
            f"publish_error={self._publish_error or self._publisher_error}",
            flush=True,
        )

    def report(self) -> dict[str, object]:
        """返回可直接写入结果 JSON 的统一 Native 会话统计。"""
        # PlaybackSession 是单 owner 对象；这里只读 worker 发布的快照。
        report = dict(self._session_report)
        photogate = getattr(self, "_photogate", None)
        photogate_report = (
            photogate.report() if photogate is not None else {}
        )
        for source, target in {
            "planned_actions": "planned",
            "sent_actions": "sent",
            "executed_actions": "executed",
            "queue_underflows": "underflows",
            "terminal_reason": "reason",
        }.items():
            if target not in report and source in report:
                report[target] = report[source]
        direction_window_mode = (getattr(self, '_life_feedback_sniff', {}).get('visual_refresh', {}).get('mode')
                                 == 'direction-window-observation')
        defaults: dict[str, object] = {
            "planned": len(self._actions),
            "sent": 0,
            "executed": 0,
            "chunks": 0,
            "underflows": 0,
            "drift_p50_ms": None,
            "drift_p95_ms": None,
            "drift_max_ms": None,
            "stop_latency_ms": 0.0,
            "reason": self._publisher_error or self._publish_error or self._state,
        }
        defaults.update(report)
        transport_reason = str(defaults.get("reason") or "") or None
        failure_reason = (
            self._publisher_error
            or self._publish_error
            or self._device_error
            or self._observation_error
            or self._release_error
        )
        if failure_reason is not None:
            defaults["reason"] = failure_reason
        elif transport_reason is None:
            defaults["reason"] = self._state
        defaults["transport_reason"] = transport_reason
        if self._release_latency_ms is not None:
            defaults["stop_latency_ms"] = self._release_latency_ms
        if int(defaults.get("executed", 0)) <= 0:
            defaults["drift_p50_ms"] = None
            defaults["drift_p95_ms"] = None
            defaults["drift_max_ms"] = None
        if "action_counts" not in defaults:
            defaults["action_counts"] = {
                "tap": int(defaults.get("tap_actions", 0)),
                "flick": int(defaults.get("flick_actions", 0)),
                "down": int(defaults.get("hold_starts", 0)),
                "move": int(defaults.get("hold_moves", 0)),
                "up": int(defaults.get("hold_releases", 0)),
            }
        observation_complete = bool(
            self._state == "finished"
            and self._session_state == "finished"
            and self._final_chunk_published
            and not self._expected_commands
            and not self._observation_cancelled
            and self._observation_error is None
            and int(defaults.get("executed", 0))
            == int(defaults.get("planned", len(self._actions)))
        )
        if observation_complete:
            observation_reason = None
        elif self._observation_error is not None:
            observation_reason = self._observation_error
        elif self._observation_cancelled:
            observation_reason = "会话在完整设备回读前取消"
        elif self._state != "finished" or self._session_state != "finished":
            observation_reason = (
                "会话终态不是 finished："
                f"backend={self._state} session={self._session_state}"
            )
        elif not self._playback_observation_started:
            observation_reason = "会话尚未启动"
        else:
            observation_reason = (
                "等待设备命令回读："
                f"pending={len(self._expected_commands)}"
            )
        absolute_drift_valid = bool(
            observation_complete
            and int(defaults.get("executed", 0)) > 0
            and defaults.get("drift_p95_ms") is not None
            and defaults.get("drift_max_ms") is not None
            and self._clock_basis == "probe-midpoint"
            and self._clock_uncertainty_ms is not None
            and self._clock_uncertainty_ms <= 1.0
        )
        drift_p95 = defaults.get("drift_p95_ms")
        drift_max = defaults.get("drift_max_ms")
        conservative_p95 = (
            float(drift_p95) + float(self._clock_uncertainty_ms)
            if absolute_drift_valid and drift_p95 is not None
            else None
        )
        conservative_max = (
            float(drift_max) + float(self._clock_uncertainty_ms)
            if absolute_drift_valid and drift_max is not None
            else None
        )
        timing_gate_passed = bool(
            conservative_p95 is not None
            and conservative_p95 <= 3.0
            and conservative_max is not None
            and conservative_max <= 8.0
            and int(defaults.get("underflows", 0)) == 0
        )
        defaults.update({
            "run_id": self._run_id,
            "native_random_great": getattr(self, "_random_great_report", {"enabled": False, "status": "disabled"}),
            "life_feedback": {"enabled": getattr(self, "life_feedback_enabled", False),
                              "ordinary_single_tap_enabled": getattr(self, "_simple_single_tap_feedback", False),
                              "configuration": {
                                  "observation_clock_enabled": getattr(self, "_native_clock_trial", False),
                                  "visual_refresh_requested": getattr(self, "_native_visual_refresh_enabled", False),
                                  "visual_refresh_selected": bool(getattr(self, "life_feedback_enabled", False)
                                      and getattr(self, "_native_clock_trial", False)
                                      and getattr(self, "_native_visual_refresh_enabled", False)),
                              },
                              "summary": getattr(self, "_life_feedback_summary", {}),
                              "model": ("visual-direction-windows-v2" if direction_window_mode else "visual-refresh-observations-v1" if getattr(self,
                                  "_life_feedback_sniff", {}).get("visual_refresh", {}).get("mode")
                                  == "visual-refresh-observation" else "continuous-single-tap-observations-v5"),
                              "distinct_visual_events_measured": False,
                              "continuation": getattr(self, "_life_feedback_sniff", {}).get("continuation", {}),
                              "tickets": self._feedback_ticket_report(),
                              "visual_guard": {"requested": getattr(self, "_visual_phase_guard_requested", False),
                                  "effective": getattr(self, "_visual_phase_guard", False),
                                  "epoch": getattr(self, "_visual_phase_guard_epoch", 0)},
                              "ignored_reasons": getattr(self, "_life_feedback_sniff", {}).get("ignored_reasons", {}),
                              "disabled_reason": (getattr(self, "_life_feedback_disabled_reason", None)
                                  or getattr(self, "_feedback_ticket_disabled_reason", None)),
                              "stat_units": ({"sightings":"fresh-frames-with-colour",
                                  "neutral_baseline_frames":"qualified-fresh-frames-without-strong-direction",
                                  "fresh_direction_frames":"fresh-direction-frames",
                                  "qualified_direction_windows":"qualified-direction-windows",
                                  "debounced_reports":"qualified-direction-windows",
                                  "single_tap_observations":"disabled-in-direction-window-mode",
                                  "fast_observations":"fast-direction-frames","slow_observations":"slow-direction-frames",
                                  "fast_votes":"fast-direction-frames","slow_votes":"slow-direction-frames",
                                  "direction_votes":"fresh-direction-frames"} if direction_window_mode else {"sightings": "fresh-frames-with-colour",
                                  "debounced_reports": "visual-refresh-observations",
                                  "single_tap_observations": "disabled-in-visual-refresh-mode",
                                  "visual_refresh_observations": "visual-refresh-observations",
                                  "fast_observations": "fast-visual-refresh-observations",
                                  "slow_observations": "slow-visual-refresh-observations",
                                  "fast_votes": "eligible-fast-visual-refresh-observations",
                                  "slow_votes": "eligible-slow-visual-refresh-observations",
                                  "direction_votes": "eligible-visual-refresh-observations"}
                                  if getattr(self, "_life_feedback_sniff", {}).get("visual_refresh", {}).get("mode")
                                  == "visual-refresh-observation" else {"sightings": "fresh-frames-with-colour",
                                  "debounced_reports": "post-single-tap-direction-observations",
                                  "single_tap_observations": "post-independent-executed-single-taps",
                                  "fast_observations": "post-single-tap-fast-observations",
                                  "slow_observations": "post-single-tap-slow-observations",
                                  "fast_votes": "eligible-fast-single-tap-observations",
                                  "slow_votes": "eligible-slow-single-tap-observations",
                                  "direction_votes": "eligible-single-tap-observations"}),
                              "sampling_events_capacity": 128,
                              "sampling_events_dropped": getattr(self, "_life_feedback_summary", {}).get("events_dropped", 0),
                              "sniff": getattr(self, "_life_feedback_sniff", {}),
                              "receipt_windows": list(getattr(self, "_phase_receipt_diagnostics", [])),
                              "receipt_windows_capacity": 128,
                              "receipt_windows_dropped": getattr(self, "_phase_receipt_diagnostics_dropped", 0),
                              "commit_receipts_capacity": 64,
                              "commit_receipts_dropped": getattr(self, "_phase_receipts_dropped", 0),
                              "input_history_capacity": 64,
                              "input_history_dropped": getattr(self, "_feedback_input_history_dropped", 0),
                              "commit_receipts": [dict(commit=row[0], actual_s=row[1],
                                  abs_execution_residual_ms=row[2], signed_execution_residual_ms=row[3],
                                  planned_s=row[4], clock_uncertainty_ms=row[5])
                                  for row in getattr(self, "_phase_receipts", ()) if len(row) == 6],
                              "sampling_events": getattr(self, "_life_feedback_report", []),
                              "phase_events": list(getattr(self, "_phase_events", [])),
                              "game_clock": getattr(self, "_game_clock_report", {}),
                              "phase_owner_totals_ms": dict(getattr(self, "_phase_owner_totals", {})),
                              "last_applied_effect": (asdict(self.phase_effect_snapshot())
                                  if self.phase_effect_snapshot() is not None else None),
                              "phase_status": asdict(self.phase_status_snapshot())},
            "state": self._state,
            "native_device_claim": (dict(required=True, ownership_warning=self._native_ownership_warning,
                cleanup_done=self._native_ownership_cleanup_done.is_set(),
                startup_rollback_status=getattr(self, "_native_startup_rollback_status", None),
                **(self._native_device_claim.report() if self._native_device_claim is not None
                   else {'state': 'not-acquired', 'settled': self._native_ownership_setup_done.is_set()}))
                if getattr(self, '_native_clock_trial', False) else {'required': False}),
            "native_clock_observer": self._native_clock_observer_report(),
            "session_state": self._session_state,
            "first_action_anchor_s": self._first_action_anchor_s,
            "start_decision": getattr(self, "_start_decision", None),
            "start_evidence": (self._start_evidence_ticket.report()
                if getattr(self, "_start_evidence_ticket", None) is not None else
                {"state": "failed" if getattr(photogate, "triggered", False) else "not-triggered",
                 "warnings": list(getattr(photogate, "_diagnostic_warnings", []))
                    + ([self._start_evidence_warning] if getattr(self, "_start_evidence_warning", None) else [])}),
            "execution_timing": self._execution_timing.report(),
            "first_chunk_pipeline": self._first_chunk_pipeline_report(),
            "touch_y": float(
                getattr(self, "_config", {}).get("judgement_y", TOUCH_Y)
            ),
            "jlog_path": str(self._jlog_path) if self._jlog_path is not None else None,
            "jlog_io": getattr(getattr(self, "_device", None), "jlog_io_diagnostics", {}),
            "chunk_timing": self._chunk_timing_report(),
            "frozen_offsets": dict(self._frozen_offsets),
            "frozen_timing_offset_ms": self._frozen_timing_offset_ms,
            "startup_probe": self._startup_probe_report(),
            "executed_observation_supported": True,
            "executed_observation_complete": observation_complete,
            "executed_observation_reason": observation_reason,
            "expected_commands_pending": len(self._expected_commands),
            "published_commands": self._published_commands,
            "observed_commands": self._observed_commands,
            "calibration_chunks": self._calibration_chunks,
            "executed_chunks": self._calibration_chunks,
            "calibration_correction_ms": self._calibration_correction_ms,
            "timing_trial": {
                "startup": self._startup_timing_trial_report(),
                "wait_cost_recovery": self._compiler_timing_trial_report(),
                "wait_jitter_guard": {
                    "enabled": getattr(self, "_wait_cost_estimator", None) is not None,
                    **(
                        self._wait_cost_estimator.report()
                        if getattr(self, "_wait_cost_estimator", None) is not None
                        else {}
                    ),
                },
            },
            "drift_rate_correction_enabled": (
                getattr(self, "_drift_rate_estimator", None) is not None
            ),
            "drift_rate_estimate": getattr(
                self, "_drift_rate_estimate", None
            ),
            "drift_rate_slope_ms_per_s": (
                getattr(
                    self, "_drift_rate_estimator", None
                ).last_slope_ms_per_s
                if getattr(self, "_drift_rate_estimator", None) is not None
                else None
            ),
            "clock_offset_ms": (
                self._device_clock_offset_s * 1000.0
                if self._device_clock_offset_s is not None
                else None
            ),
            "clock_basis": self._clock_basis,
            "clock_uncertainty_ms": self._clock_uncertainty_ms,
            "execution_timestamp": "commit-end",
            "drift_scope": (
                "absolute-host-estimate"
                if self._clock_basis == "probe-midpoint"
                else "relative-device-timeline"
            ),
            "absolute_drift_valid": absolute_drift_valid,
            "conservative_drift_p95_ms": conservative_p95,
            "conservative_drift_max_ms": conservative_max,
            "timing_gate_passed": timing_gate_passed,
            "device_offsets": dict(self._last_observed_offsets),
            "game_terminal_reason": self._game_terminal_reason,
            "cancelled_pending_commands": self._cancelled_pending_commands,
            "cancelled_pending_actions": self._cancelled_pending_actions,
            "release_confirmed": self._release_confirmed is True,
            "release_error": self._release_error,
            **getattr(self, "_release_diagnostics", {}),
            "cleanup_warning": getattr(self, "_cleanup_warning", None),
            "publish_error": self._publish_error,
            "publisher_error": self._publisher_error,
            "device_error": self._device_error,
            "observation_error": self._observation_error,
            **photogate_report,
        })
        # 旧谱面副本路径未在此统计漏键；缺省字段不能误报为已禁用。
        jitter_report = getattr(self, "_cooperative_jitter_report", None)
        if jitter_report is not None:
            defaults["cooperative_jitter"] = jitter_report
        cancelled_logs = getattr(self, '_cancelled_prestart_logs', None)
        if cancelled_logs is not None:
            defaults["cancelled_prestart_logs"] = dict(cancelled_logs)
        return defaults

    def _freeze_cancelled_probe(self):
        if getattr(self, "_cancelled_probe_snapshot", None) is not None:
            return
        # 只冻结原有最多三条探测，不等锁、不发送，不再发布探测完成或时钟资格。
        active = getattr(self, "_startup_probe_active", None)
        expected = tuple(getattr(self, "_probe_expected", ()))
        if len(expected) > 3:
            expected = ()
        self._cancelled_probe_snapshot = dict(expected=expected, index=0,
            generation=getattr(self._device, "_reset_generation", None),
            source_generation=getattr(self, "_startup_probe_source_generation", None),
            before_cancel=not getattr(self, "_observation_cancelled", False),
            refined=bool(getattr(self, "_startup_probe_refinement_enabled", False)),
            probe_generation=None if active is None else active.get("generation"),
            last_cursor=None if active is None else active.get("last_cursor"),
            raw_start_cursor=None if active is None else active.get("raw_start_cursor"),
            host_send_s=getattr(self, "_probe_published_at", None))

    def _record_cancelled_prestart_log(self, command, cursor, category):
        try:
            state = getattr(self, "_cancelled_prestart_logs", None)
            if state is None:
                state = dict(total=0, cleanup_candidates=0, queued_probe=0, unknown=0,
                    possible_touch=0, dropped=0, samples=(), authorization=False,
                    no_touch_evidence=False, release_authority="NativeMinitouchDevice")
                self._cancelled_prestart_logs = state
            state["total"] += 1
            state[category] += 1
            if command.split(" ", 1)[0] in {"d", "m"}:
                state["possible_touch"] += 1
            if len(state["samples"]) < 16:
                state["samples"] += (dict(cursor=cursor, command=command[:96], category=category),)
            else:
                state["dropped"] += 1
        except Exception:
            # 附加诊断不得改变清理、原异常或独立设备释放状态机。
            pass

    def _observe_cancelled_prestart(self, command, received_s, cursor, reader):
        self._freeze_cancelled_probe()
        snapshot = self._cancelled_probe_snapshot
        release_window = False
        try:
            # 仅接受原Device方法的同代原始游标；注入reader或缺来源不能猜边界。
            if (isinstance(self._device, NativeMinitouchDevice)
                    and getattr(reader, "__self__", None) is self._device
                    and getattr(reader, "__func__", None) is NativeMinitouchDevice.log_records_since):
                lock = self._device._reset_lock
                if lock.acquire(blocking=False):
                    try:
                        # 与既有release_diagnostics相同字段，非阻塞读取；锁忙绝不等清理。
                        generation = snapshot["generation"]
                        current_generation = self._device._reset_generation
                        fence = self._device._release_send_cursor
                        release_window = (type(generation) is int and generation > 0
                            and snapshot["before_cancel"] is True
                            and type(snapshot["source_generation"]) is int
                            and snapshot["source_generation"] == generation
                            and type(current_generation) is int and generation == current_generation
                            and type(fence) is int and fence >= 0 and type(cursor) is int and cursor > fence)
                    finally:
                        lock.release()
        except Exception:
            release_window = False
        if release_window:
            candidate = command in {"w 0", "c", "r", *(f"u {i}" for i in range(10))}
            self._record_cancelled_prestart_log(command, cursor,
                "cleanup_candidates" if candidate else "unknown")
            return
        # 已排队的旧probe仍核验，但只推进取消诊断副本，绝不更新原完成事件、样本或映射。
        expected, index = snapshot["expected"], snapshot["index"]
        valid = index < len(expected) and command == expected[index]
        if snapshot["refined"]:
            start, previous = snapshot["raw_start_cursor"], snapshot["last_cursor"]
            valid = (valid and type(snapshot["generation"]) is int
                and snapshot["generation"] == snapshot["probe_generation"] == getattr(self._device, "_reset_generation", None)
                and type(start) is int and cursor > start
                and (previous is None or cursor == previous + 1))
        sent = snapshot["host_send_s"]
        valid = valid and type(sent) in (int, float) and math.isfinite(sent) and received_s >= sent
        self._record_cancelled_prestart_log(command, cursor, "queued_probe" if valid else "unknown")
        if not valid:
            self._fail_observation("取消前启动探测未闭合、命令失配或来源不明")
        snapshot["index"] += 1
        snapshot["last_cursor"] = cursor

    def _publish_startup_probe_locked(self):
        if self._device_start_cancel.is_set():
            raise InterruptedError('启动探测已取消')
        if not getattr(self, '_startup_probe_refinement_enabled', False):
            self._startup_probe_source_generation = getattr(self._device, "_reset_generation", None)
            self._probe_expected = deque(('c', 'w 0', 'c'))
            self._probe_complete.clear()
            self._probe_published_at = self._clock()
            self._device.publish('c\nw 0\nc\n')
            return
        with self._startup_probe_lock:
            if (self._startup_probe_active is not None or self._probe_expected or self._startup_probe_frozen
                    or self._playback_observation_started or self._first_action_anchor_s is not None
                    or self._state in {'ready', 'running'}):
                raise RuntimeError('启动探测存在未闭合回执或时间轴已冻结')
            generation = getattr(self._device, '_reset_generation', None)
            if type(generation) is not int or generation <= 0:
                raise RuntimeError('启动探测缺少本轮设备generation')
            if self._startup_probe_samples and generation != self._startup_probe_samples[0]['generation']:
                raise RuntimeError('启动探测设备generation变化')
            self._probe_expected = deque(('c', 'w 0', 'c'))
            self._probe_complete.clear()
            self._probe_published_at = self._clock()
            self._startup_probe_active = dict(attempt=len(self._startup_probe_samples) + 1,
                generation=generation, host_send_s=self._probe_published_at, raw_start_cursor=self._log_cursor,
                first_cursor=None, last_cursor=None, complete=False)
            self._startup_probe_source_generation = generation
            self._device.publish('c\nw 0\nc\n')

    def _observe_startup_probe(self, command, start_ms, end_ms, received_s, cursor):
        with self._startup_probe_lock:
            sample = self._startup_probe_active
            if sample is None or not self._probe_expected:
                self._fail_observation('启动探测收到未发布或迟到的jlog')
            if (getattr(self._device, '_reset_generation', None) != sample['generation']
                    or cursor <= sample['raw_start_cursor'] or sample['last_cursor'] is not None
                    and cursor != sample['last_cursor'] + 1):
                self._fail_observation('启动探测generation或连续原始游标不匹配')
            if command != self._probe_expected[0]:
                self._fail_observation('启动探测命令失配：' + command)
            if not math.isfinite(received_s) or received_s < sample['host_send_s']:
                self._fail_observation('启动探测宿主接收时间不可信')
            if sample['first_cursor'] is None:
                sample['first_cursor'] = cursor
            sample['last_cursor'] = cursor
            sample['host_last_received_s'] = received_s
            self._probe_expected.popleft()
            if command == 'w 0':
                device_s = start_ms / 1000
                lower_d, upper_d = device_time_enclosure(device_s, JLOG_DEVICE_UNCERTAINTY_S)
                lower = math.nextafter(sample['host_send_s'] - upper_d, -math.inf)
                upper = math.nextafter(received_s - lower_d, math.inf)
                sample.update(host_wait_received_s=received_s, device_wait_start_s=device_s,
                    offset_lower_s=lower, offset_upper_s=upper,
                    uncertainty_ms=(upper - lower) * 500,
                    round_trip_s=received_s - sample['host_send_s'])
            if not self._probe_expected:
                # 必须等尾c闭合才发布样本；w0到达不能提前授资格或改变输入时间轴。
                sample['complete'] = True
                self._startup_probe_samples = (*self._startup_probe_samples, dict(sample))
                self._startup_probe_active = None
                self._probe_published_at = None
                self._probe_complete.set()

    def _refine_startup_probe(self, deadline, observe_wait, should_stop):
        if self._startup_probe_frozen:
            return
        refine_deadline = min(deadline, time.monotonic() + self.STARTUP_PROBE_REFINE_SECONDS)
        try:
            while True:
                if self._device_start_cancel.is_set() or should_stop is not None and should_stop():
                    raise InterruptedError('用户已停止任务')
                samples = self._startup_probe_samples
                if not samples or self._startup_probe_active is not None or not self._probe_complete.is_set():
                    raise RuntimeError('启动探测尚未完整排空')
                if max(row['offset_lower_s'] for row in samples) > min(row['offset_upper_s'] for row in samples):
                    raise RuntimeError('启动探测offset区间不相容或设备时钟跳变')
                best = min(samples, key=lambda row: row['uncertainty_ms'])
                if best['uncertainty_ms'] <= 1:
                    reason = 'qualified-first' if len(samples) == 1 else 'qualified-refinement'
                    break
                if (len(samples) >= self.STARTUP_PROBE_MAX_ATTEMPTS
                        or refine_deadline - time.monotonic() < self.STARTUP_PROBE_MIN_REMAINING_SECONDS):
                    best, reason = samples[0], 'coarse-complete-no-qualified-sample'
                    break
                with self._device_start_commit_lock:
                    if should_stop is not None and should_stop():
                        raise InterruptedError('用户已停止任务')
                    self._publish_startup_probe_locked()
                if should_stop is not None and should_stop():
                    raise InterruptedError('用户已停止任务')
                while not self._probe_complete.is_set() and time.monotonic() < refine_deadline:
                    if self._device_start_cancel.is_set() or should_stop is not None and should_stop():
                        raise InterruptedError('用户已停止任务')
                    self._probe_complete.wait(timeout=min(.05, max(0., refine_deadline - time.monotonic())))
                    if not self._probe_complete.is_set():
                        observe_wait()
                if not self._probe_complete.is_set():
                    raise RuntimeError('已发送的启动探测在总预算内未完整回读')
            with self._device_start_commit_lock, self._startup_probe_lock:
                if (self._device_start_cancel.is_set() or should_stop is not None and should_stop()):
                    raise InterruptedError('用户已停止任务')
                if (self._startup_probe_active is not None or self._probe_expected
                        or not self._probe_complete.is_set() or self._playback_observation_started
                        or self._first_action_anchor_s is not None or self._state in {'ready', 'running'}
                        or getattr(self._device, '_reset_generation', None) != best['generation']):
                    raise RuntimeError('启动探测冻结时会话或回执边界已变化')
                # 选择真实单个样本的完整区间；不以多样本交集伪造更高精度，曲中绝不再写。
                self._device_clock_offset_s = (best['offset_lower_s'] + best['offset_upper_s']) / 2
                self._clock_uncertainty_ms = best['uncertainty_ms']
                self._first_read_delay_s = min(.015, max(.001, best['round_trip_s'] / 2))
                self._clock_basis = 'probe-midpoint'
                self._startup_probe_selection = best['attempt']
                self._startup_probe_reason = reason
                self._startup_probe_frozen = True
        except RuntimeError as exc:
            self._startup_probe_reason = 'failed:' + str(exc)
            self._state = 'failed'
            self._cancel_device_start(.05)
            self._emergency_stop_device_with_budget(.05)
            raise

    def _startup_probe_report(self):
        if not getattr(self, '_startup_probe_refinement_enabled', False):
            return dict(enabled=False, reason='disabled')
        with self._startup_probe_lock:
            return dict(enabled=self._startup_probe_refinement_enabled, frozen=self._startup_probe_frozen,
                max_attempts=self.STARTUP_PROBE_MAX_ATTEMPTS, refinement_budget_s=self.STARTUP_PROBE_REFINE_SECONDS,
                selected_attempt=self._startup_probe_selection, reason=self._startup_probe_reason,
                attempts=[dict(row) for row in self._startup_probe_samples],
                pending=dict(self._startup_probe_active) if self._startup_probe_active is not None else None)

    def _input_observation_context(self):
        if not (getattr(self, '_random_great_identity_enabled', False)
                or getattr(self, '_random_great_feedback_enabled', False)):
            return None, None
        snapshot = self.observation_clock_snapshot()
        if not self._observation_clock_ready(snapshot, self._clock()):
            return None, None
        return (snapshot.identity, snapshot.epoch, snapshot.trust_revision), self.observation_provenance()

    def _observe_input_transaction(self, command, start_s, end_s, *, publication_context=(None, None)):
        """触控写入可能早于SYN_REPORT；只积累连续核验命令，不改既有end执行统计。"""
        kind = command.split(' ', 1)[0]
        transaction = getattr(self, '_observed_touch_transaction', None)
        if kind in {'d', 'm', 'u'}:
            if transaction is None:
                key, provenance = self._input_observation_context()
                if (key, provenance) != publication_context:
                    key = provenance = None
                self._observed_touch_transaction = (start_s, self._observed_commands, key, provenance)
            elif transaction[2:] != publication_context:
                self._observed_touch_transaction = transaction[:2] + (None, None)
            return None
        self._observed_touch_transaction = None
        if kind == 'c':
            if transaction is not None and transaction[0] <= start_s <= end_s:
                key, provenance = self._input_observation_context()
                if (transaction[2] is None or (transaction[2], transaction[3]) != (key, provenance)
                        or transaction[2:] != publication_context):
                    return transaction[:2] + (None, None)
                return transaction
        elif transaction is not None:
            self._geometry_input_proof_disabled_reason = 'touch-transaction-without-commit'
        return None
