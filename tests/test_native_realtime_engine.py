"""Native Realtime Engine V2：binding、差分、调度与相位同步测试。

真实 trace 用例只在本机存在 `.local` 证据时运行；其他机器上自动跳过，
保证 `scripts/verify.ps1` 可移植。
"""

from __future__ import annotations

import json
import queue
import socket
import threading
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from agent.realtime import native_engine
from agent.realtime import native_play as native_play_module
from agent.realtime.chart_timeline import ChartTimeline
from agent.realtime.engine import RealtimeEngine
from agent.realtime.life_monitor import LifeGuard, LifeReading
from agent.realtime.native_minitouch import (
    NativeMinitouchDevice,
    _parse_surface_rotation,
)
from agent.realtime.native_play import (
    NativeMinitouchBackend,
    NativeStartPhotogate,
    resolve_native_start_gate_policy,
)
from agent.realtime.prepare_popup import CooperativePreparePopupDetector
from agent.realtime.run_reporting import result_report_payload
from scripts import native_sync_offline as sync_front


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHART_306 = PROJECT_ROOT / "resource" / "charts" / "bestdori" / "306" / "hard.json"
CHART_64 = PROJECT_ROOT / "resource" / "charts" / "bestdori" / "64" / "expert.json"
CHART_48 = PROJECT_ROOT / "resource" / "charts" / "bestdori" / "48" / "expert.json"
CHART_165 = (
    PROJECT_ROOT / "resource" / "charts" / "bestdori" / "165" / "expert.json"
)
TRACE_64 = (
    PROJECT_ROOT / ".local" / "cooperative-regression-20260901-2228"
    / "realtime-20260901-222842" / "trace.jsonl"
)
TRACE_165 = (
    PROJECT_ROOT / ".local" / "local-regression-20260901-2237-2244"
    / "realtime-20260901-224424" / "trace.jsonl"
)


requires_native = pytest.mark.skipif(
    not native_engine.available(),
    reason="Native 模块未构建（运行 scripts/build_native_realtime.ps1）",
)


@pytest.mark.skipif(not native_engine.available(), reason="native 未构建")
def test_native_module_imports_and_has_version():
    assert native_engine.native_version()
    assert native_engine.unavailable_reason() is None


@requires_native
def test_native_chart_timeline_matches_python_counts():
    python = ChartTimeline.from_json(CHART_306)
    native = native_engine.compile_chart(CHART_306)
    assert native.judgement_count == len(python.judgements)
    assert native.hold_count == len(python.hold_paths)
    assert native.start_time_s == pytest.approx(python.start_time_s)
    assert native.end_time_s == pytest.approx(python.end_time_s)
    assert native.bestdori_song_id == 306
    assert native.difficulty == "hard"
    assert native.level == 20


@requires_native
@pytest.mark.parametrize(
    ("direction", "width"),
    [
        ("Left", 1),
        ("Right", 2),
        ("Left", 3),
        ("Right", 4),
        ("Left", 5),
        ("Right", 6),
        ("Left", 7),
    ],
)
def test_native_special_directional_sizes_keep_direction_and_width(
    tmp_path: Path,
    direction: str,
    width: int,
):
    path = tmp_path / f"directional-{direction}-{width}.json"
    path.write_text(json.dumps([
        {"type": "BPM", "beat": 0, "bpm": 120},
        {
            "type": "Directional",
            "beat": 2,
            "lane": 3,
            "direction": direction,
            "width": width,
        },
    ]), encoding="utf-8")

    native = native_engine.compile_chart(path)
    judgement = native.judgements()[0]
    action = native.compile_actions({})[0]

    assert judgement["direction"] == direction
    assert judgement["directional_width"] == width
    assert action["kind"] == "flick"
    assert action["flick_direction"] == direction


@pytest.mark.parametrize("chart_path", [CHART_306, CHART_64, CHART_165])
def test_native_pure_chart_keeps_non_hold_judgements(chart_path: Path):
    if not native_engine.available():
        pytest.skip("native 未构建")
    python_timeline = ChartTimeline.from_json(chart_path)
    native = native_engine.compile_chart(chart_path).compile_actions({})
    transient = {
        int(action["note_index"]): action
        for action in native
        if action["kind"] in {"tap", "flick"}
        and int(action["contact"]) < 0
    }
    expected = [
        judgement
        for judgement in python_timeline.judgements
        if judgement.kind == "tap"
    ]
    assert len(transient) == len(expected)
    for judgement in expected:
        action = transient[judgement.note_index]
        assert action["due_s"] == pytest.approx(judgement.time_s)
        assert int(action["lane"]) == judgement.lane
        assert action["kind"] == ("flick" if judgement.flick else "tap")


def _compile_full_touch_script(actions, *, end_time_s: float) -> list[str]:
    compiler = native_engine.touch_script_compiler()
    return list(compiler.compile(
        list(actions),
        {
            "song_offset_s": 0.0,
            "press_bias_ms": 0,
            "judgement_y": 590.0,
            "lane_centers": [190, 340, 490, 640, 790, 940, 1090],
            "max_wait_ms": 250,
            "tap_duration_ms": 50,
            "flick_duration_ms": 80,
            "slide_step_s": 0.010,
        },
        0.0,
        True,
        float(end_time_s),
    ))


@requires_native
def test_submillisecond_event_gaps_do_not_charge_nonexistent_waits():
    compiler = native_engine.touch_script_compiler(offsets={"wait_ms": 0.7})
    actions = [{"kind": "tap", "lane": lane, "due_s": i * 0.1 + lane * 0.0001,
                "contact": -1, "target_x": -1.0, "flick_direction": None}
               for i in range(100) for lane in (0, 1)]
    script = compiler.compile(actions, {"judgement_y": 590.0}, 0, 10.1, True)
    elapsed_ms = 0.0
    downs = 0
    for line in script:
        if line.startswith("w "):
            elapsed_ms += float(line.split()[1]) + 0.7
        if line.startswith("d "):
            due_ms = (downs // 2) * 100 + (downs % 2) * 0.1
            assert abs(elapsed_ms - due_ms) < 3
            downs += 1
    assert downs == 200


def _assert_protocol_lifecycle(script: list[str]) -> None:
    active: set[int] = set()
    for raw in script:
        parts = raw.strip().split()
        if not parts:
            continue
        command = parts[0]
        if command == "d":
            contact = int(parts[1])
            assert contact not in active, f"重复 DOWN: {raw!r}"
            active.add(contact)
        elif command == "m":
            assert int(parts[1]) in active, f"悬空 MOVE: {raw!r}"
        elif command == "u":
            contact = int(parts[1])
            assert contact in active, f"悬空 UP: {raw!r}"
            active.remove(contact)
        elif command == "r":
            active.clear()
    assert active == set(), f"脚本结束仍有触点未释放: {sorted(active)}"


@requires_native
def test_chart_48_hold_tails_and_protocol_are_complete():
    python_timeline = ChartTimeline.from_json(CHART_48)
    native_timeline = native_engine.compile_chart(CHART_48)
    actions = list(native_timeline.compile_actions({}))
    assert len(python_timeline.hold_paths) == native_timeline.hold_count == 87
    assert sum(path.tail.flick for path in python_timeline.hold_paths) == 12

    by_note: dict[int, list[dict[str, object]]] = {}
    for action in actions:
        by_note.setdefault(int(action["note_index"]), []).append(action)
    lane_centers = [190, 340, 490, 640, 790, 940, 1090]
    for path in python_timeline.hold_paths:
        hold_actions = by_note[path.note_index]
        down = next(action for action in hold_actions if action["kind"] == "down")
        terminal_kind = "flick" if path.tail.flick else "up"
        terminal = next(
            action for action in hold_actions
            if action["kind"] == terminal_kind
            and action["due_s"] == pytest.approx(path.tail.time_s)
        )
        assert terminal["contact"] == down["contact"]
        if path.tail.lane != path.points[-2].lane:
            tail_move = next(
                action for action in hold_actions
                if action["kind"] == "move"
                and action["due_s"] == pytest.approx(path.tail.time_s)
            )
            assert tail_move["contact"] == down["contact"]
            assert tail_move["target_x"] == pytest.approx(
                lane_centers[round(path.tail.lane)]
            )

    script = _compile_full_touch_script(
        actions,
        end_time_s=float(native_timeline.end_time_s) + 0.2,
    )
    _assert_protocol_lifecycle(script)


@requires_native
def test_same_timestamp_chord_downs_commit_without_serial_waits():
    actions = list(native_engine.compile_chart(CHART_48).compile_actions({}))
    groups: dict[float, list[dict[str, object]]] = {}
    for action in actions:
        if action["kind"] in {"tap", "flick"} and int(action["contact"]) < 0:
            groups.setdefault(round(float(action["due_s"]), 6), []).append(action)
    due_s, chord = next(
        (due, group) for due, group in groups.items() if len(group) >= 2
    )
    script = _compile_full_touch_script(chord, end_time_s=due_s + 0.2)
    commands = [line.strip() for line in script if line.strip()]
    down_indexes = [
        index for index, line in enumerate(commands) if line.startswith("d ")
    ]
    assert len(down_indexes) == len(chord)
    # 首拍前允许拆分长 wait；真正的和弦 DOWN 必须连续进入同一 commit。
    assert down_indexes == list(
        range(down_indexes[0], down_indexes[0] + len(chord))
    )
    assert commands[down_indexes[-1] + 1] == "c"
    _assert_protocol_lifecycle(script)


@requires_native
def test_native_minitouch_client_publishes_exact_bytes():
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    received: list[bytes] = []

    def accept_loop() -> None:
        connection, _ = listener.accept()
        while True:
            chunk = connection.recv(65536)
            if not chunk:
                break
            received.append(chunk)
        connection.close()

    worker = threading.Thread(target=accept_loop, daemon=True)
    worker.start()
    payload = "d 0 10 20 50\nc\nw 12\nu 0\nc\n"
    client = native_engine.minitouch_client()
    assert client.connect("127.0.0.1", port)
    assert client.publish(payload)
    diagnostics = dict(client.last_publish_diagnostics)
    assert diagnostics["payload_bytes"] == len(payload.encode("utf-8"))
    assert diagnostics["send_calls"] >= 1
    assert diagnostics["sent_bytes"] == diagnostics["payload_bytes"]
    assert diagnostics["success"] is True
    client.close()
    worker.join(timeout=3)
    listener.close()
    assert b"".join(received).decode() == payload


@requires_native
def test_scheduler_deadline_conversion_and_lateness_metrics():
    timeline = native_engine.compile_chart(CHART_306)
    engine = native_engine.NativeRealtimeEngine(timeline)
    engine.start(song_offset_s=-6.0, press_bias_ms=30)
    # 全部动作在到期后 1000 秒一次性派发，lateness 指标必须有值。
    batch = engine.tick(1000.0)
    stats = engine.stats()
    assert len(batch) == len(engine.actions)
    assert stats["dispatched"] == len(engine.actions)
    assert stats["late_count"] == len(engine.actions)
    assert stats["late_max_ms"] > 0
    assert 0 < stats["late_p50_ms"] <= stats["late_p95_ms"]
    assert engine.stop() == []


@requires_native
def test_scheduler_stop_releases_active_hold():
    engine = native_engine.NativeRealtimeEngine(CHART_306)
    first_down = next(
        action for action in engine.actions if action["kind"] == "down"
    )
    first_up = next(
        action for action in engine.actions if action["kind"] == "up"
    )
    engine.start(song_offset_s=0.0)
    # 派发第一个 hold 头但不到尾：此刻该触点必须仍处于按下状态。
    dispatched = engine.tick(first_up["due_s"] - 0.01)
    releases = engine.stop()
    active_downs = [
        action for action in dispatched if action["kind"] == "down"
    ]
    assert active_downs
    assert first_down["due_s"] < first_up["due_s"] - 0.01
    assert releases
    assert all(release["kind"] == "up" for release in releases)
    assert {r["contact"] for r in releases} == {
        action["contact"] for action in active_downs
    }


@requires_native
def test_native_touch_script_uses_controller_touch_line_by_default():
    script = native_engine.compile_touch_script([
        {
            "kind": "tap",
            "lane": 3,
            "contact": -1,
            "target_x": 640.0,
            "due_s": 0.0,
            "note_index": 0,
            "flick_direction": None,
        }
    ])

    assert any(
        line.startswith("d ") and line.split()[2:4] == ["640", "590"]
        for line in script
    )


def test_engine_selection_defaults_to_legacy():
    # Native 默认关闭，即使模块可用也不接管真实演奏。
    assert native_engine.resolve_engine(
        {"native_realtime_enabled": False},
        chart_available=True,
    ) == "legacy"
    assert native_engine.resolve_engine(None, chart_available=True) == "legacy"
    # 显式开启后必须 fail-closed，不得以缺谱面为由静默回退。
    with pytest.raises(RuntimeError, match="谱面"):
        native_engine.resolve_engine(
            {"native_realtime_enabled": True},
            chart_available=False,
        )


def test_engine_selection_fails_closed_when_import_fails(monkeypatch):
    monkeypatch.delitem(
        sys.modules, "maabangdream_realtime", raising=False
    )
    real_native_dir = str(native_engine._NATIVE_DIR)
    monkeypatch.setattr(native_engine, "_module", None)
    monkeypatch.setattr(native_engine, "_import_error", "simulated failure")
    monkeypatch.setattr(
        native_engine,
        "_NATIVE_DIR",
        PROJECT_ROOT / ".local" / "missing-native",
    )
    # 之前测试可能已把真实 native 目录留在 sys.path 上，必须一并移除，
    # 否则 import 仍会成功。
    monkeypatch.setattr(
        sys,
        "path",
        [entry for entry in sys.path if entry != real_native_dir],
    )
    assert native_engine.available() is False
    with pytest.raises(RuntimeError, match="Native"):
        native_engine.resolve_engine(
            {"native_realtime_enabled": True},
            chart_available=True,
        )


def test_native_backend_owns_input_from_first_note_and_reports_session(
    monkeypatch,
):
    events: list[str] = []

    class Clock:
        value = 0.0

        def __call__(self) -> float:
            return self.value

    class NativeBackend:
        exclusive = True
        active = False

        @property
        def takeover(self) -> bool:
            return True

        def arm(self) -> None:
            events.append("arm")

        def observe_start_frame(self, image, now: float) -> float:
            return now + 0.030

        def start(self, anchor_s: float) -> None:
            assert anchor_s > 0
            self.active = True
            events.append("start")

        def poll(self, now: float) -> None:
            assert self.active
            events.append("poll")

        def stop(self) -> None:
            events.append("stop")

        def report(self) -> dict[str, object]:
            return {
                "planned": 637,
                "sent": 637,
                "executed": 632,
                "action_counts": {"tap": 341, "down": 87},
                "chunks": 12,
                "underflows": 0,
                "drift_p50_ms": 0.8,
                "drift_p95_ms": 2.4,
                "drift_max_ms": 5.1,
                "stop_latency_ms": 80.0,
                "reason": "completed",
            }

    class ForbiddenDetector:
        def detect(self, image, now):
            raise AssertionError("Native 接管后不得运行视觉音符检测")

    class ForbiddenPlanner:
        timing_offset_ms = 17

        def update(self, notes, now):
            raise AssertionError("Native 接管后不得运行 Python planner")

        def reset(self, now):
            raise AssertionError("Native 接管后不得派发 Legacy cleanup")

    class ForbiddenTouch:
        def synchronize(self):
            raise AssertionError("Native 接管后不得操作 Legacy 触控")

        def dispatch(self, actions):
            raise AssertionError("Native 接管后不得派发 Legacy 动作")

        def close(self):
            events.append("legacy-close")

    class AliveDetector:
        def detect(self, image):
            return LifeReading(True, 1000)

    class LifeRecorder:
        supports_frame_metadata = True
        frames = []
        traced = []

        def record_native_life(self, image, timestamp, value, **kwargs):
            assert backend.active
            self.frames.append((timestamp, value, kwargs))

        def record(self, *args, **kwargs):
            self.traced.append((int(args[0][0, 0, 0]), args[1], kwargs["frame_metadata"]))

        def close(self):
            pass

    class ForbiddenFeedback:
        sightings = 0
        reports = 0

        def detect(self, image):
            raise AssertionError("Native 接管后不得检测 FAST/SLOW")

    class ForbiddenTimingController:
        current_offset_ms = 17
        fast_samples = 0
        slow_samples = 0
        valid_samples = 0
        ignored_samples = 0
        ignored_reasons: dict[str, int] = {}

        def update(self, feedback, now, *, eligible, ignored_reason):
            raise AssertionError("Native 单局偏移必须冻结")

    clock = Clock()
    monkeypatch.setattr(
        "agent.realtime.engine.time.sleep",
        lambda seconds: setattr(clock, "value", clock.value + seconds),
    )
    backend = NativeBackend()
    recorder = LifeRecorder()
    engine = RealtimeEngine(
        ForbiddenDetector(),
        ForbiddenPlanner(),
        ForbiddenTouch(),
        clock,
        life_detector=AliveDetector(),
        life_guard=LifeGuard(confirm_frames=1),
        timing_feedback_detector=ForbiddenFeedback(),
        timing_controller=ForbiddenTimingController(),
        native_backend=backend,
        debug_recorder=recorder,
    )

    def capture() -> np.ndarray:
        events.append("capture")
        sequence = events.count("capture")
        request_s = clock.value
        clock.value += 0.2
        capture.frame_metadata = {"sequence": sequence, "request_s": request_s,
                                  "reused": sequence > 3}
        return np.full((720, 1280, 3), sequence, dtype=np.uint8)

    stats = engine.run(
        capture,
        lambda: False,
        duration_seconds=1,
        target_fps=60,
    )

    assert events[0] == "arm"
    assert events.count("start") == 1
    assert 4 <= events.count("capture") <= 5
    assert events[-2:] == ["stop", "legacy-close"]
    assert stats.engine_mode == "native"
    assert stats.dispatched_actions == 637
    assert stats.action_counts == {"tap": 341, "down": 87}
    assert stats.native_report["executed"] == 632
    assert stats.native_report["underflows"] == 0
    assert stats.initial_timing_offset_ms == stats.final_timing_offset_ms == 17
    assert recorder.frames
    assert all(value == 1000 and flags["visible"] and flags["alive_confirmed"]
               for _, value, flags in recorder.frames)
    assert recorder.traced
    for pixel, observed_s, metadata in recorder.traced:
        assert metadata["sequence"] == pixel
        assert metadata["observed_s"] == observed_s
        assert metadata["request_s"] == pytest.approx(observed_s - .2)
        assert metadata["reused"] == (pixel > 3)
    assert all(flags["frame_metadata"]["observed_s"] == observed_s
               for observed_s, _, flags in recorder.frames)


def test_native_start_photogate_maps_first_note_to_delayed_anchor():
    gate = NativeStartPhotogate(
        stable_duration_ms=250.0,
        grace_ms=0.0,
        change_threshold=3.0,
        playfield_detector=lambda _image: True,
    )
    stable = np.full((720, 1280, 3), 30, dtype=np.uint8)
    changed = stable.copy()
    changed[510:536, :, :] = 32

    # 60 FPS 下约 250ms 即可完成稳定门控，不能再固定等待 200 帧。
    for index in range(17):
        assert gate.observe(stable, index / 60.0) is None

    anchor = gate.observe(changed, 17 / 60.0)

    assert gate.frozen is True
    assert gate.waited_frames == 15
    assert gate.triggered is True
    assert anchor == pytest.approx(16.5 / 60.0 + 0.190)
    assert gate.report()["photogate_latency_ms"] == pytest.approx(190.0)


def test_native_start_photogate_requires_consecutive_stability_and_abs_change():
    gate = NativeStartPhotogate(
        stable_duration_ms=100.0,
        grace_ms=0.0,
        change_threshold=3.0,
        latency_ms=30.0,
        playfield_detector=lambda _image: True,
    )
    stable = np.full((720, 1280, 3), 30, dtype=np.uint8)
    brighter = stable.copy()
    brighter[510:536] = 32
    darker = stable.copy()
    darker[510:536] = 28

    assert gate.observe(stable, 0.00) is None
    assert gate.observe(stable, 0.05) is None
    # 开场闪光必须打断连续稳定计时，不能累计零散的安静帧。
    assert gate.observe(brighter, 0.08) is None
    assert gate.stable_since_s is None
    assert gate.observe(stable, 0.10) is None
    assert gate.observe(stable, 0.12) is None
    assert gate.observe(stable, 0.21) is None
    assert gate.frozen is True

    # 音符离开检测带造成的变暗同样是有效变化。
    anchor = gate.observe(darker, 0.23)
    assert anchor == pytest.approx(0.250)
    assert gate.trigger_score == pytest.approx(6.0)


def test_native_start_photogate_ignores_prelude_during_grace():
    gate = NativeStartPhotogate(
        stable_duration_ms=100.0,
        grace_ms=500.0,
        change_threshold=3.0,
        latency_ms=30.0,
        playfield_detector=lambda _image: True,
    )
    stable = np.full((720, 1280, 3), 30, dtype=np.uint8)
    prelude = stable.copy()
    prelude[510:536] = 32

    assert gate.observe(stable, 0.00) is None
    assert gate.observe(stable, 0.11) is None
    assert gate.frozen is True
    assert gate.observe(prelude, 0.20) is None
    assert gate.ignored_prelude_events == 1
    assert gate.observe(stable, 0.30) is None

    anchor = gate.observe(prelude, 0.62)
    assert anchor == pytest.approx(0.650)
    assert gate.triggered is True
    report = gate.report()
    assert report["photogate_wait_ms"] == pytest.approx(620.0)
    assert report["photogate_grace_ms"] == 500.0
    assert [event["event"] for event in report["photogate_events"]] == [
        "playfield-visible",
        "stable",
        "ignored-prelude",
        "ignored-prelude",
        "trigger",
    ]


def test_native_start_photogate_rejects_transition_before_playfield():
    gate = NativeStartPhotogate(
        stable_duration_ms=100.0,
        grace_ms=500.0,
        change_threshold=3.0,
        latency_ms=30.0,
    )
    loading = np.full((720, 1280, 3), 30, dtype=np.uint8)
    loading_transition = loading.copy()
    loading_transition[510:536] = 80

    assert gate.observe(loading, 0.00) is None
    assert gate.observe(loading, 0.11) is None
    assert gate.observe(loading, 0.30) is None
    # 加载页停稳后出现的全屏转场不能冒充首音。
    assert gate.observe(loading_transition, 0.70) is None
    assert gate.triggered is False

    playfield = loading.copy()
    cv2.rectangle(playfield, (942, 35), (964, 51), (80, 220, 40), -1)
    cv2.rectangle(playfield, (968, 29), (1184, 55), (210, 210, 210), 2)
    cv2.rectangle(playfield, (970, 32), (1181, 52), (80, 220, 40), -1)
    for center in (190, 340, 490, 640, 790, 940, 1090):
        cv2.circle(playfield, (center, 590), 10, (220, 220, 220), -1)
    first_note = playfield.copy()
    first_note[510:536] = 32

    assert gate.observe(playfield, 1.00) is None
    assert gate.observe(playfield, 1.11) is None
    assert gate.observe(playfield, 1.40) is None
    assert gate.observe(playfield, 1.65) is None
    anchor = gate.observe(first_note, 1.75)

    assert anchor is not None
    assert gate.triggered is True


def test_native_start_gate_uses_lifecycle_specific_stability_not_song_offset():
    single = resolve_native_start_gate_policy("calibration-rehearsal")
    cooperative = resolve_native_start_gate_policy("cooperative")

    assert single.mode == "single-playfield-first-note"
    assert single.stable_duration_ms == 250.0
    assert cooperative.mode == "cooperative-playfield-confirmed"
    assert cooperative.stable_duration_ms == 120.0
    assert single.grace_ms == cooperative.grace_ms == 500.0


def test_minitouch_surface_rotation_parses_bounded_values():
    assert _parse_surface_rotation("SurfaceOrientation: 1") == 1
    assert _parse_surface_rotation("SurfaceOrientation: 3") == 3
    assert _parse_surface_rotation("no rotation line") == 0
    assert _parse_surface_rotation("SurfaceOrientation: 9") == 0


def test_touch_point_rotation_mappings_cover_all_orientations():
    assert NativeMinitouchBackend._rotate_touch_point(
        190, 590, max_x=720, max_y=1280, rotation=1
    ) == (129, 190)
    assert NativeMinitouchBackend._rotate_touch_point(
        190, 590, max_x=720, max_y=1280, rotation=3
    ) == (590, 1089)
    assert NativeMinitouchBackend._rotate_touch_point(
        190, 590, max_x=1280, max_y=720, rotation=2
    ) == (1089, 129)
    assert NativeMinitouchBackend._rotate_touch_point(
        190, 590, max_x=1280, max_y=720, rotation=0
    ) == (190, 590)


def test_publish_maps_portrait_surface_coordinates_before_jlog():
    backend = object.__new__(NativeMinitouchBackend)
    backend._device = SimpleNamespace(
        max_x=720,
        max_y=1280,
        surface_rotation=1,
    )

    mapped = backend._apply_touch_surface_mapping([
        "c",
        "w 181",
        "d 7 190 590 50",
        "m 7 200 585 50",
        "u 7",
        "c",
    ])

    assert mapped == [
        "c",
        "w 181",
        "d 7 129 190 50",
        "m 7 134 200 50",
        "u 7",
        "c",
    ]


def _synthetic_playfield() -> np.ndarray:
    """构造可通过 PlayfieldDetector 的 720p 演奏场帧。"""
    frame = np.full((720, 1280, 3), 28, dtype=np.uint8)
    cv2.rectangle(frame, (942, 35), (964, 51), (80, 220, 40), -1)
    cv2.rectangle(frame, (968, 29), (1184, 55), (210, 210, 210), 2)
    cv2.rectangle(frame, (970, 32), (1181, 52), (80, 220, 40), -1)
    for center in (190, 340, 490, 640, 790, 940, 1090):
        cv2.circle(frame, (center, 590), 10, (220, 220, 220), -1)
    return frame


def _synthetic_prepare_popup() -> np.ndarray:
    """构造带“其他成员正在准备中”弹窗的协力演奏场帧。"""
    frame = _synthetic_playfield()
    cv2.rectangle(frame, (375, 418), (904, 534), (250, 250, 250), -1)
    # 左侧粉红八分音符图标（H=165，保证落入检测器的粉色区间）。
    cv2.circle(frame, (455, 476), 26, (144, 59, 230), -1)
    return frame


def _synthetic_popup_like_double_flick() -> np.ndarray:
    """构造会被弹窗启发式误认、但只覆盖局部判定带的双 FLICK 首音。"""
    frame = _synthetic_playfield()
    cv2.rectangle(frame, (570, 505), (710, 535), (250, 250, 250), -1)
    cv2.circle(frame, (590, 520), 6, (144, 59, 230), -1)
    return frame


def test_prepare_popup_detector_identifies_only_cooperative_popup():
    detector = CooperativePreparePopupDetector()

    assert detector(_synthetic_playfield()) is False
    assert detector(_synthetic_prepare_popup()) is True


@pytest.mark.parametrize("require_solid_panel", [False, True])
def test_prepare_popup_detector_handles_scaled_popup(require_solid_panel):
    detector = CooperativePreparePopupDetector(require_solid_panel=require_solid_panel)

    # 缩放动画中弹窗可能只有完整尺寸的几成，仍必须被识别。
    frame = _synthetic_playfield()
    cv2.rectangle(frame, (570, 460), (710, 491), (250, 250, 250), -1)
    cv2.circle(frame, (590, 476), 6, (144, 59, 230), -1)

    assert detector(frame) is True


def test_prepare_popup_detector_rejects_popup_like_double_flick():
    detector = CooperativePreparePopupDetector()

    assert detector(_synthetic_popup_like_double_flick()) is False


def test_cooperative_photogate_ignores_prepare_popup_transitions():
    gate = NativeStartPhotogate(
        stable_duration_ms=120.0,
        grace_ms=500.0,
        latency_ms=30.0,
        mode="cooperative-playfield-confirmed",
    )
    playfield = _synthetic_playfield()
    popup = _synthetic_prepare_popup()

    assert gate.observe(playfield, 0.00) is None
    assert gate.observe(playfield, 0.13) is None
    assert gate.frozen is True
    # 宽限期内的变化只记忽略，不触发。
    assert gate.observe(playfield, 0.20) is None
    assert gate.observe(playfield, 0.65) is None

    # 弹窗突然出现：必须拦截并重置基线，而不是当成第一颗音符。
    assert gate.observe(popup, 0.70) is None
    assert gate.triggered is False
    assert gate.frozen is False
    assert gate.observe(popup, 0.80) is None
    assert gate.triggered is False
    # 弹窗消失同样只重置基线。
    assert gate.observe(playfield, 0.90) is None
    assert gate.triggered is False

    # 弹窗结束后重新稳定、度过宽限，真实首音才允许触发。
    assert gate.observe(playfield, 1.03) is None
    assert gate.observe(playfield, 1.10) is None
    assert gate.observe(playfield, 1.60) is None
    assert gate.frozen is True
    first_note = playfield.copy()
    first_note[510:536] = 32
    anchor = gate.observe(first_note, 2.15)

    assert anchor is not None
    report = gate.report()
    assert report["photogate_prepare_popup_enabled"] is True
    assert report["photogate_prepare_popup_frames"] == 2
    assert report["photogate_prepare_popup_blocked_events"] == 2
    event_names = [
        event["event"] for event in report["photogate_events"]
    ]
    assert "prepare-popup-visible" in event_names
    assert "prepare-popup-gone" in event_names


def test_popup_like_first_note_triggers_after_stable_baseline():
    """真实弹窗结束后，首批双 FLICK 不得重置歌曲时钟。"""
    gate = NativeStartPhotogate(
        stable_duration_ms=100.0,
        grace_ms=0.0,
        latency_ms=30.0,
        mode="cooperative-playfield-confirmed",
    )
    playfield = _synthetic_playfield()
    popup = _synthetic_prepare_popup()

    assert gate.observe(popup, 0.00) is None
    assert gate.observe(popup, 0.10) is None
    assert gate.observe(playfield, 0.20) is None
    assert gate.observe(playfield, 0.30) is None
    assert gate.observe(playfield, 0.41) is None
    assert gate.frozen is True

    first_note = _synthetic_popup_like_double_flick()
    assert CooperativePreparePopupDetector()(first_note) is False
    anchor = gate.observe(first_note, 0.50)

    assert anchor is not None
    report = gate.report()
    assert report["photogate_prepare_popup_frames"] == 2


def test_popup_like_first_note_triggers_when_popup_never_appears():
    """准备弹窗根本不出现时，首批双 FLICK 仍必须触发歌曲时钟。"""
    gate = NativeStartPhotogate(
        stable_duration_ms=100.0,
        grace_ms=0.0,
        mode="cooperative-playfield-confirmed",
    )
    playfield = _synthetic_playfield()
    first_note = _synthetic_popup_like_double_flick()

    assert gate.observe(playfield, 0.00) is None
    assert gate.observe(playfield, 0.11) is None
    assert gate.frozen is True
    anchor = gate.observe(first_note, 0.20)

    assert anchor is not None
    report = gate.report()
    assert report["photogate_prepare_popup_frames"] == 0


def test_one_frame_popup_flash_finishes_before_first_note():
    """冻结后弹窗只闪一帧时，消失后仍应接受首批双 FLICK。"""
    gate = NativeStartPhotogate(
        stable_duration_ms=100.0,
        grace_ms=0.0,
        mode="cooperative-playfield-confirmed",
    )
    playfield = _synthetic_playfield()
    popup = _synthetic_prepare_popup()
    first_note = _synthetic_popup_like_double_flick()

    assert gate.observe(playfield, 0.00) is None
    assert gate.observe(playfield, 0.11) is None
    assert gate.frozen is True

    assert gate.observe(popup, 0.20) is None
    assert gate.frozen is False
    assert gate.observe(playfield, 0.30) is None
    assert gate.observe(playfield, 0.41) is None
    assert gate.observe(playfield, 0.52) is None
    assert gate.frozen is True
    anchor = gate.observe(first_note, 0.60)

    assert anchor is not None
    report = gate.report()
    assert report["photogate_prepare_popup_frames"] == 1
    assert report["photogate_prepare_popup_blocked_events"] == 2


def test_cooperative_photogate_blocks_broad_prepare_dim():
    gate = NativeStartPhotogate(
        stable_duration_ms=100.0,
        grace_ms=0.0,
        latency_ms=30.0,
        mode="cooperative-playfield-confirmed",
    )
    playfield = _synthetic_playfield()

    assert gate.observe(playfield, 0.00) is None
    assert gate.observe(playfield, 0.11) is None
    assert gate.frozen is True

    # 弹窗背景变暗会让判定带全宽变化；即使弹窗主体未被识别，也不能
    # 把它当成第一颗音符。
    dimmed = playfield.copy()
    dimmed[510:536] = 60
    assert gate.observe(dimmed, 0.20) is None
    assert gate.triggered is False
    assert gate.frozen is False

    # 重新建立基线后，窄列音符变化仍正常触发。
    assert gate.observe(dimmed, 0.31) is None
    assert gate.observe(dimmed, 0.42) is None
    assert gate.frozen is True
    first_note = dimmed.copy()
    first_note[510:536, 600:680] = 32
    anchor = gate.observe(first_note, 0.50)

    assert anchor is not None
    report = gate.report()
    event_names = [
        event["event"] for event in report["photogate_events"]
    ]
    assert "broad-change-blocked" in event_names


@pytest.mark.parametrize("changed_width", [80, 240, 400])
def test_cooperative_photogate_accepts_localized_directional_like_changes(
    changed_width: int,
):
    """合成样本只验证 35% 门禁边界，不替代 Special 真机几何验收。"""
    gate = NativeStartPhotogate(
        stable_duration_ms=100.0,
        grace_ms=0.0,
        latency_ms=30.0,
        mode="cooperative-playfield-confirmed",
    )
    playfield = _synthetic_playfield()

    assert gate.observe(playfield, 0.00) is None
    assert gate.observe(playfield, 0.11) is None
    assert gate.frozen is True

    first_note = playfield.copy()
    left = (first_note.shape[1] - changed_width) // 2
    first_note[510:536, left:left + changed_width] = 200

    assert gate.observe(first_note, 0.20) is not None
    assert gate.triggered is True
    assert "broad-change-blocked" not in {
        event["event"] for event in gate.report()["photogate_events"]
    }


def test_legacy_lifecycle_waits_for_popup_and_first_note_before_completion():
    from agent.realtime.playfield_monitor import PlayfieldLifecycleMonitor

    playfield = _synthetic_playfield()
    absent = np.zeros_like(playfield)
    popup = [False]
    gate = NativeStartPhotogate(
        stable_duration_ms=100, grace_ms=0,
        mode="cooperative-playfield-confirmed",
        popup_detector=lambda _: popup[0],
    )
    monitor = PlayfieldLifecycleMonitor(
        start_gate=gate, missing_checks=2, active_check_interval_seconds=0,
    )
    assert monitor.observe(playfield, 0) == "waiting"
    popup[0] = True
    assert monitor.observe(playfield, 0.2) == "waiting"
    assert monitor.observe(absent, 0.3) == "waiting"
    popup[0] = False
    for now in (0.4, 0.5, 0.7, 0.9):
        assert monitor.observe(playfield, now) == "waiting"
    note = playfield.copy()
    note[510:536, 600:680] = 200
    assert monitor.observe(note, 1.0) == "active"
    assert monitor.observe(absent, 1.1) == "missing"
    assert monitor.observe(absent, 1.2) == "completed"


def test_single_photogate_does_not_enable_prepare_popup_gate():
    gate = NativeStartPhotogate(
        stable_duration_ms=120.0,
        grace_ms=500.0,
        mode="single-playfield-first-note",
    )

    assert gate.report()["photogate_prepare_popup_enabled"] is False


def test_engine_waits_for_photogate_then_switches_to_5hz_monitor(monkeypatch):
    class Clock:
        value = 0.0

        def __call__(self) -> float:
            return self.value

    class NativeBackend:
        exclusive = True
        active = False
        observed_at: list[float] = []
        started_at: float | None = None

        @property
        def takeover(self) -> bool:
            return True

        def arm(self) -> None:
            pass

        def observe_start_frame(self, image, now: float) -> float | None:
            self.observed_at.append(now)
            return now + 0.030 if len(self.observed_at) == 3 else None

        def start(self, anchor_s: float) -> None:
            self.active = True
            self.started_at = anchor_s

        def poll(self, now: float) -> None:
            assert self.active

        def stop(self) -> None:
            pass

        def report(self) -> dict[str, object]:
            return {
                "planned": 1,
                "sent": 1,
                "executed": 1,
                "action_counts": {"tap": 1},
            }

    class ForbiddenDetector:
        def detect(self, image, now):
            raise AssertionError("photogate 前后均不得运行音符检测")

    class ForbiddenPlanner:
        timing_offset_ms = 0

        def update(self, notes, now):
            raise AssertionError("photogate 前后均不得运行 planner")

        def reset(self, now):
            raise AssertionError("Native 不得运行 Legacy cleanup")

    class Touch:
        def dispatch(self, actions):
            raise AssertionError("Native 等待首拍时也不得派发 Legacy 输入")

        def close(self):
            pass

    backend = NativeBackend()

    class PostStartLifeDetector:
        calls = 0

        def detect(self, image):
            assert backend.active, "photogate 触发前只允许截图与首拍检测"
            self.calls += 1
            return LifeReading(True, 1000)

    clock = Clock()
    capture_times: list[float] = []
    life_detector = PostStartLifeDetector()
    monkeypatch.setattr(
        "agent.realtime.engine.time.sleep",
        lambda seconds: setattr(clock, "value", clock.value + seconds),
    )
    engine = RealtimeEngine(
        ForbiddenDetector(),
        ForbiddenPlanner(),
        Touch(),
        clock,
        life_detector=life_detector,
        life_guard=LifeGuard(confirm_frames=1),
        native_backend=backend,
    )

    def capture() -> np.ndarray:
        capture_times.append(clock.value)
        clock.value += 0.002
        return np.zeros((720, 1280, 3), dtype=np.uint8)

    engine.run(
        capture,
        lambda: False,
        duration_seconds=1,
        target_fps=60,
    )

    assert backend.started_at == pytest.approx(backend.observed_at[2] + 0.030)
    assert backend.observed_at[1] - backend.observed_at[0] < 0.030
    post_start_gaps = [
        current - previous
        for previous, current in zip(capture_times[2:], capture_times[3:])
    ]
    assert post_start_gaps
    assert min(post_start_gaps) >= 0.19
    assert life_detector.calls >= 1


def test_result_payload_exposes_native_session_counts():
    from agent.realtime.engine import EngineStats

    stats = EngineStats(
        processed_frames=7,
        dispatched_actions=637,
        stopped=False,
        engine_mode="native",
        native_report={
            "planned": 637,
            "sent": 637,
            "executed": 632,
            "chunks": 12,
            "underflows": 0,
        },
    )

    payload = result_report_payload(
        None,
        stats,
        timing_offset_ms=17,
        suggested_timing_offset_ms=None,
    )

    assert payload["engine_mode"] == "native"
    assert payload["native"]["planned"] == 637
    assert payload["native"]["sent"] == 637
    assert payload["native"]["executed"] == 632


def test_native_backend_publishes_first_chunk_from_photogate_anchor(monkeypatch):
    actions = [
        {
            "kind": "tap",
            "due_s": 2.0,
            "lane": 1,
            "contact": -1,
            "target_x": 340.0,
            "flick_direction": 0,
            "note_index": 0,
        },
        {
            "kind": "tap",
            "due_s": 2.5,
            "lane": 2,
            "contact": -1,
            "target_x": 490.0,
            "flick_direction": 0,
            "note_index": 1,
        },
    ]

    class Timeline:
        def compile_actions(self, config):
            return list(actions)

    class Offsets:
        def __init__(
            self,
            *,
            down_ms=0.0,
            up_ms=0.0,
            move_ms=0.0,
            wait_ms=0.0,
            interval_ms=0.0,
        ):
            self.down_ms = down_ms
            self.up_ms = up_ms
            self.move_ms = move_ms
            self.wait_ms = wait_ms
            self.interval_ms = interval_ms

    class Calibrator:
        def __init__(self):
            self.offsets = Offsets(down_ms=0.25)
            self.event_count = 0
            self.sample_counts = {
                "down": 1,
                "up": 0,
                "move": 0,
                "wait": 0,
                "interval": 0,
            }

        def observe(self, event):
            self.event_count += 1

        def correction_ms(self, previous):
            return 0.0

        def reset(self):
            self.event_count = 0
            self.offsets = Offsets(down_ms=0.25)

    compiler_calls: list[tuple] = []

    class Compiler:
        def __init__(self):
            self.offsets = Offsets(move_ms=7.0)
            self._receipts: list[dict[str, object]] = []

        def compile(self, *args):
            compiler_calls.append(args)
            compiled_actions = list(args[0])
            if compiled_actions:
                script = [
                    "d 7 340 590 50\n",
                    "d 8 490 590 50\n",
                    "c\n",
                ]
                self._receipts = [
                    {
                        "line_index": index,
                        "planned_engine_s": float(action["due_s"]),
                        "action_token": index + 1,
                        "command": "d",
                    }
                    for index, action in enumerate(compiled_actions)
                ]
                return script
            self._receipts = []
            return ["c\n"]

        def execution_receipts(self):
            return list(self._receipts)

        def add_residual_ms(self, value):
            assert value == pytest.approx(0.0)

        def set_offsets(self, offsets):
            self.offsets = offsets

    class Device:
        connected = False
        max_x = 1280
        max_y = 720
        max_contacts = 10
        recent_logs: list[str] = []

        def __init__(self):
            self.published: list[str] = []
            self.emergency_stops = 0
            self.logs: list[str] = []
            self.device_ms = 1000.0

        def start(self, *, cancel_event=None):
            assert cancel_event is not None
            self.connected = True

        def publish(self, text: str):
            self.published.append(text)
            for command in text.splitlines():
                command = command.strip()
                if not command:
                    continue
                event = {
                    "st": self.device_ms,
                    "et": self.device_ms + 0.1,
                    "c": 0.1,
                    "cmd": command,
                }
                self.logs.append("jlog " + json.dumps(event))
                self.device_ms += 0.1

        def logs_since(self, cursor: int):
            return len(self.logs), self.logs[cursor:]

        def request_reset(self) -> bool:
            return False

        def emergency_stop(self):
            self.emergency_stops += 1
            self.connected = False
            return True

        def stop(self):
            self.connected = False
            return True

    class Session:
        def __init__(self, publish):
            self._publish = publish
            self.state = "idle"
            self.sent = 0
            self.chunks = 0
            self.anchor = None
            self.executed = 0
            self.execution_observations: list[tuple[float, float]] = []
            self.owner_threads: list[int] = []
            self.finished_event = threading.Event()

        def _record_owner(self):
            self.owner_threads.append(threading.get_ident())

        def arm(self, session_actions, config):
            self._record_owner()
            assert session_actions == actions
            self.state = "armed"
            return True

        def start(self, anchor):
            self._record_owner()
            self.anchor = anchor
            self.state = "running"
            return True

        def publish(self):
            self._record_owner()
            if self.chunks >= 2:
                return False
            first = self.chunks == 0
            ok = self._publish({
                "sequence": self.chunks + 1,
                "window_start_s": 10.0 if first else 10.7,
                "window_end_s": 10.7 if first else 10.8,
                "actions": (
                    [
                        {"action": actions[0], "engine_due_s": self.anchor},
                        {
                            "action": actions[1],
                            "engine_due_s": self.anchor + 0.5,
                        },
                    ]
                    if first else []
                ),
                # 所有高层动作已 sent 后仍需空的尾事件切片。
                "final_chunk": not first,
            })
            if ok:
                self.chunks += 1
                if first:
                    self.sent = len(actions)
            return ok

        def poll(self):
            self._record_owner()
            return self.state

        def cancel(self, reason):
            self._record_owner()
            self.state = "cancelled"
            return True

        def finish(self, reason):
            self._record_owner()
            if self.sent != len(actions):
                return False
            self.state = "finished"
            self.finished_event.set()
            return True

        def observe_minitouch_log(self, event):
            self._record_owner()

        def observe_execution(self, planned, actual, count):
            self._record_owner()
            if self.executed + count > self.sent:
                return False
            self.execution_observations.append((planned, actual))
            self.executed += count
            return True

        def reset_calibration(self):
            self._record_owner()

        def report(self):
            self._record_owner()
            return {
                "planned": len(actions),
                "sent": self.sent,
                "executed": self.executed,
                "chunks": self.chunks,
                "underflows": 0,
                "reason": self.state,
            }

    device = Device()
    sessions: list[Session] = []
    session_configs: list[dict[str, object]] = []

    def session_factory(**kwargs):
        session_configs.append(dict(kwargs["config"]))
        session = Session(kwargs["publish"])
        sessions.append(session)
        return session

    monkeypatch.setattr(native_engine, "available", lambda: True)
    monkeypatch.setattr(native_engine, "compile_chart", lambda path: Timeline())
    monkeypatch.setattr(
        native_engine, "touch_script_compiler", lambda offsets=None: Compiler()
    )
    monkeypatch.setattr(native_engine, "latency_calibrator", Calibrator)
    monkeypatch.setattr(
        native_engine,
        "parse_minitouch_log",
        lambda line: {
            "start_ms": json.loads(line[5:])["st"],
            "end_ms": json.loads(line[5:])["et"],
            "cost_ms": json.loads(line[5:])["c"],
            "command": json.loads(line[5:])["cmd"],
        },
    )
    backend = NativeMinitouchBackend(
        "chart.json",
        adb_path="adb",
        serial="serial",
        clock=lambda: 10.0,
        press_bias_ms=0,
        device=device,
        session_factory=session_factory,
        photogate=NativeStartPhotogate(
            stable_duration_ms=1.0,
            grace_ms=0.0,
            playfield_detector=lambda _image: True,
        ),
        publisher_poll_ms=5,
        require_probe=True,
    )

    backend.arm()
    backend.arm()
    assert backend.wait_until_ready(1.0) is True
    assert len(sessions) == 1
    backend.configure_timing_offset(17)
    stable = np.full((720, 1280, 3), 30, dtype=np.uint8)
    changed = stable.copy()
    changed[510:536] = 32
    assert backend.observe_start_frame(stable, 9.8) is None
    assert backend.observe_start_frame(stable, 9.9) is None
    anchor = backend.observe_start_frame(changed, 10.0)
    # Profile 正偏移沿用既有语义（提前输入），且本局启动后保持冻结。
    assert anchor == pytest.approx(10.122)

    backend.start(anchor)
    with pytest.raises(RuntimeError, match="启动前"):
        backend.configure_timing_offset(33)
    assert sessions[0].finished_event.wait(timeout=1)
    backend.stop()

    assert sessions[0].anchor == pytest.approx(10.122)
    assert len(compiler_calls) == 2
    (
        compiled_actions,
        config,
        start_s,
        final_chunk,
        end_s,
        future_down_reservations,
    ) = compiler_calls[0]
    assert [item["note_index"] for item in compiled_actions] == [0, 1]
    assert [item["due_s"] for item in compiled_actions] == pytest.approx(
        [10.122, 10.622]
    )
    assert config["song_offset_s"] == config["press_bias_ms"] == 0
    assert start_s == 10.0
    assert final_chunk is False
    assert end_s == 10.7
    assert future_down_reservations == []
    assert compiler_calls[1][0] == []
    assert compiler_calls[1][3] is True
    assert compiler_calls[1][4] == 10.8
    assert device.published[-1].startswith("c\n")
    assert backend.report()["frozen_timing_offset_ms"] == 17
    assert backend.report()["touch_y"] == 590.0
    assert backend.report()["executed_observation_supported"] is True
    assert backend.report()["executed_observation_complete"] is True
    assert backend.report()["executed"] == 2
    assert backend.report()["published_commands"] == 4
    assert backend.report()["observed_commands"] == 4
    assert backend.report()["calibration_chunks"] == 2
    chunk_records = backend.report()["chunk_timing"]["records"]
    publishes = [row for row in chunk_records if row["event"] == "publish"]
    calibrations = [row for row in chunk_records if row["event"] == "calibration"]
    assert len(publishes) == len(calibrations) == 2
    for published, calibration in zip(publishes, calibrations):
        assert published["sequence"] == calibration["sequence"]
        assert published["publish_success"] is True
        assert published["compile_start_s"] <= published["compile_end_s"]
        assert published["publish_start_s"] <= published["publish_end_s"]
        assert published["used_offsets"] == calibration["used_offsets"]
        assert set(calibration["raw_offsets"]) == set(calibration["filtered_offsets"])
        assert "correction_ms" in calibration
    assert backend.report()["clock_offset_ms"] is not None
    assert backend.report()["device_offsets"]["move_ms"] == pytest.approx(7.0)
    assert backend.report()["absolute_drift_valid"] is False
    assert backend.report()["timing_gate_passed"] is False
    assert backend.report()["release_confirmed"] is True
    assert session_configs[0]["reset_timeout_s"] == pytest.approx(1.0)
    assert session_configs[0]["cancel_deadline_s"] == pytest.approx(1.0)
    assert {
        "reset_requested",
        "reset_sent",
        "reset_executed",
        "reset_execution_latency_ms",
        "release_proof",
        "forced_kill_used",
    }.issubset(backend.report())
    assert len(sessions[0].execution_observations) == 2
    timing = backend.report()["execution_timing"]
    assert timing["sample_count"] == 2
    assert timing["samples"][0][1] == timing["samples"][1][1] == 1
    assert [row[2] for row in timing["samples"]] == pytest.approx([0.0, 0.5])
    for row, (planned, actual) in zip(
        timing["samples"], sessions[0].execution_observations, strict=True
    ):
        assert row[3:6] == pytest.approx(
            [planned, actual, (actual - planned) * 1000.0]
        )
    assert [row[1] for row in timing["chunks"]] == [2, 0]
    assert timing["chunks"][0][4] == pytest.approx(
        np.median([row[5] for row in timing["samples"]])
    )
    assert timing["chunks"][1][4] is None
    assert backend.report()["execution_timing"] == timing
    # 两条同相位 DOWN 只有一次 commit，设备可见时刻必须完全相同。
    assert (
        sessions[0].execution_observations[0][1]
        == sessions[0].execution_observations[1][1]
    )
    assert sessions[0].state == "finished"
    assert set(sessions[0].owner_threads) == {
        backend._publisher_thread.ident
    }
    assert threading.get_ident() not in set(sessions[0].owner_threads)

    prearmed_device = Device()
    prearmed = NativeMinitouchBackend(
        "chart.json",
        adb_path="adb",
        serial="serial",
        clock=lambda: 20.0,
        device=prearmed_device,
        session_factory=session_factory,
        photogate=NativeStartPhotogate(
            stable_duration_ms=1.0, grace_ms=0.0
        ),
        require_probe=True,
    )
    prearmed.arm()
    assert prearmed.wait_until_ready(1.0) is True
    prearmed.stop()
    assert prearmed_device.connected is False
    assert sessions[-1].state == "cancelled"
    assert float(prearmed.report()["stop_latency_ms"]) <= 1000.0

    class LateDevice(Device):
        def __init__(self):
            super().__init__()
            self.start_entered = threading.Event()
            self.allow_start_return = threading.Event()

        def start(self, *, cancel_event=None):
            assert cancel_event is not None
            self.start_entered.set()
            self.allow_start_return.wait(timeout=2.0)
            self.connected = True

    late_device = LateDevice()
    late = NativeMinitouchBackend(
        "chart.json",
        adb_path="adb",
        serial="serial",
        clock=lambda: 30.0,
        device=late_device,
        session_factory=session_factory,
        photogate=NativeStartPhotogate(
            stable_duration_ms=1.0, grace_ms=0.0
        ),
        require_probe=True,
    )
    late.arm()
    assert late_device.start_entered.wait(timeout=1.0)
    with pytest.raises(RuntimeError, match="未 ready"):
        late.wait_until_ready(0.01)
    late.stop()

    # stop 返回时仍卡住的准备线程必须让释放门禁失败；线程稍后恢复时只能
    # 自清理，禁止重新连上并发布启动 probe。
    assert late.report()["release_confirmed"] is False
    assert late.report()["state"] == "failed"
    late_device.allow_start_return.set()
    late._device_thread.join(timeout=1.0)
    assert late._device_thread.is_alive() is False
    assert late_device.connected is False
    assert late_device.published == []

    class ProbeRaceDevice(Device):
        def __init__(self):
            super().__init__()
            self.publish_entered = threading.Event()
            self.allow_publish = threading.Event()

        def publish(self, text: str):
            self.publish_entered.set()
            self.allow_publish.wait(timeout=2.0)
            if not self.connected:
                raise RuntimeError("device closed before probe commit")
            super().publish(text)

    race_device = ProbeRaceDevice()
    race = NativeMinitouchBackend(
        "chart.json",
        adb_path="adb",
        serial="serial",
        clock=lambda: 40.0,
        device=race_device,
        session_factory=session_factory,
        photogate=NativeStartPhotogate(
            stable_duration_ms=1.0, grace_ms=0.0
        ),
        require_probe=True,
    )
    race.arm()
    assert race_device.publish_entered.wait(timeout=1.0)

    # worker 已通过 cancel 检查但卡在 publish 入口时，取消拿不到提交锁，
    # 必须先关闭设备边界；恢复后的 probe 不能落入传输。
    assert race._cancel_device_start(0.01) is False
    assert race._device_start_cancel.is_set()
    race_device.allow_publish.set()
    race._device_thread.join(timeout=1.0)
    assert race._device_thread.is_alive() is False
    assert race_device.published == []
    race.stop()


def test_native_backend_waits_for_delayed_final_jlog_before_finish():
    class Session:
        def __init__(self):
            self.executed = 0
            self.finish_calls = 0

        def report(self):
            return {
                "planned": 1,
                "sent": 1,
                "executed": self.executed,
            }

        def finish(self, reason):
            assert reason == "all-actions-executed"
            self.finish_calls += 1
            return True

        def poll(self):
            return "finished"

    session = Session()
    backend = object.__new__(NativeMinitouchBackend)
    backend._session = session
    backend._session_report = {}
    backend._session_state = "running"
    backend._session_terminal = threading.Event()
    backend._final_chunk_published = True
    backend._expected_commands = native_play_module.deque([
        native_play_module._ExpectedCommand(
            command="c",
            chunk_sequence=2,
        )
    ])
    backend._observation_error = None

    assert backend._finish_when_fully_published() is False
    assert session.finish_calls == 0
    assert backend._session_state == "running"

    # 模拟最终 commit 的 jlog/动作回执稍后才到达。
    backend._expected_commands.clear()
    session.executed = 1

    assert backend._finish_when_fully_published() is True
    assert session.finish_calls == 1
    assert backend._session_state == "finished"


def test_native_report_rejects_absolute_drift_when_clock_uncertainty_exceeds_1ms():
    backend = object.__new__(NativeMinitouchBackend)
    backend._actions = [{}]
    backend._session_report = {
        "planned": 1,
        "sent": 1,
        "executed": 1,
        "chunks": 1,
        "underflows": 0,
        "drift_p50_ms": 0.2,
        "drift_p95_ms": 0.3,
        "drift_max_ms": 0.4,
    }
    backend._publisher_error = None
    backend._publish_error = None
    backend._observation_error = None
    backend._state = "finished"
    backend._session_state = "finished"
    backend._release_latency_ms = None
    backend._release_confirmed = None
    backend._release_error = None
    backend._device_error = None
    backend._final_chunk_published = True
    backend._expected_commands = native_play_module.deque()
    backend._observation_cancelled = False
    backend._playback_observation_started = True
    backend._clock_basis = "probe-midpoint"
    backend._clock_uncertainty_ms = 1.001
    backend._run_id = "uncertainty-regression"
    backend._first_action_anchor_s = 1.0
    backend._jlog_path = None
    backend._frozen_offsets = {}
    backend._frozen_timing_offset_ms = 0
    backend._published_commands = 2
    backend._observed_commands = 2
    backend._calibration_chunks = 1
    backend._calibration_correction_ms = 0.0
    backend._device_clock_offset_s = 0.0
    backend._last_observed_offsets = {}
    backend._game_terminal_reason = "completed"
    backend._cancelled_pending_commands = 0
    backend._cancelled_pending_actions = 0
    backend._execution_timing = native_play_module._ExecutionTimingTrace()

    report = backend.report()

    assert report["executed_observation_complete"] is True
    assert report["clock_uncertainty_ms"] == pytest.approx(1.001)
    assert report["absolute_drift_valid"] is False
    assert report["conservative_drift_p95_ms"] is None
    assert report["conservative_drift_max_ms"] is None
    assert report["timing_gate_passed"] is False


def test_execution_timing_preserves_signed_partial_samples_and_snapshots():
    timing = native_play_module._ExecutionTimingTrace()
    timing.observe(1, 7, 100.0, 100.0, 99.990, 105.0)
    timing.observe(2, 7, 100.0, 101.0, 101.030, 105.0)
    partial = timing.report()
    assert partial["chunks"] == []
    assert [row[5] for row in partial["samples"]] == pytest.approx([-10, 30])
    timing.complete_chunk(7)
    timing.observe(3, 8, 100.0, 102.0, 102.050, 109.0)
    final = timing.report()
    assert final["sample_count"] == 3
    assert final["chunks"][0] == pytest.approx((7, 2, 0.0, 1.0, 10.0))
    assert final["samples"][-1][2] == 2.0
    assert len(partial["samples"]) == 2
    assert partial["chunks"] == []
    assert json.loads(json.dumps(final))["sample_count"] == 3


def test_drift_rate_estimator_waits_for_enough_span():
    estimator = native_play_module._DriftRateEstimator(min_samples=8)
    for step in range(7):
        estimator.observe(step * 0.1, step * 0.1)
    assert estimator.update() == 0.0
    assert estimator.rate == 0.0
    assert estimator.last_slope_ms_per_s is None


def test_drift_rate_estimator_converges_to_growing_late_drift():
    estimator = native_play_module._DriftRateEstimator(
        window_s=20.0, min_samples=12, min_span_s=3.0, ema_alpha=1.0
    )
    for step in range(60):
        elapsed = step * 0.2
        # 漂移以 3ms/s 增长：斜率 /1000 = 0.003。
        estimator.observe(elapsed, 4.0 + 3.0 * elapsed)
    rate = estimator.update()
    assert rate == pytest.approx(0.003, abs=0.0004)
    assert estimator.last_slope_ms_per_s == pytest.approx(3.0, abs=0.4)


def test_drift_rate_estimator_clamps_rate():
    estimator = native_play_module._DriftRateEstimator(
        window_s=10.0, min_samples=8, min_span_s=1.0,
        max_rate=0.002, ema_alpha=1.0,
    )
    for step in range(20):
        elapsed = step * 0.25
        estimator.observe(elapsed, 50.0 * elapsed)
    assert estimator.update() == 0.002


def test_drift_rate_estimator_ignores_stall_spikes():
    estimator = native_play_module._DriftRateEstimator(
        window_s=20.0, min_samples=12, min_span_s=3.0, ema_alpha=1.0
    )
    for step in range(50):
        elapsed = step * 0.2
        drift = 3.0 * elapsed
        # 8 秒处注入一次 60ms 停顿尖峰；中位数斜率不应被它拉偏。
        if 7.8 <= elapsed <= 8.0:
            drift += 60.0
        estimator.observe(elapsed, drift)
    rate = estimator.update()
    assert rate == pytest.approx(0.003, abs=0.0006)


def test_drift_rate_estimator_dead_zone_suppresses_tiny_slope():
    estimator = native_play_module._DriftRateEstimator(
        window_s=10.0, min_samples=8, min_span_s=1.0,
        dead_zone_ms_per_s=0.5, ema_alpha=1.0,
    )
    for step in range(16):
        estimator.observe(step * 0.25, 0.2 * step * 0.25)
    assert estimator.update() == 0.0


def test_backend_feeds_chunk_median_drift_to_rate_estimator():
    """速率估计必须吃 chunk 中位数，而不是同 commit 的成簇回执。

    真实设备回执成簇到达：同一 chunk 内所有动作共享 actual_s，逐条回执
    喂最小二乘会把斜率带偏甚至翻符号（MuMu 实测曾估计出负速率，反而把
    w 拉长）。这里验证每个 chunk 只贡献一个中位数样本。
    """
    class Calibrator:
        event_count = 2

        def __init__(self):
            self.offsets = SimpleNamespace(
                down_ms=3.0, up_ms=2.0, move_ms=1.0,
                wait_ms=0.5, interval_ms=0.0,
            )
            self.reset_calls = 0

        def correction_ms(self, used_offsets):
            return 1.5

        def sample_counts(self):
            return {
                "down": 1, "up": 1, "move": 1,
                "wait": 1, "interval": 1,
            }

        def reset(self):
            self.reset_calls += 1

    class Compiler:
        def __init__(self):
            self.rate_corrections = []
            self.residuals = []

        def add_residual_ms(self, value):
            self.residuals.append(value)

        def set_offsets(self, offsets):
            pass

        def set_rate_correction(self, rate):
            self.rate_corrections.append(rate)

    class Recorder:
        def __init__(self):
            self.completed = []

        def complete_chunk(self, sequence):
            self.completed.append(sequence)

    class Estimator:
        def __init__(self):
            self.samples = []

        def observe(self, elapsed_s, drift_ms):
            self.samples.append((elapsed_s, drift_ms))

        def update(self):
            return 0.003

    backend = object.__new__(native_play_module.NativeMinitouchBackend)
    backend._chunk_drift_points = {7: [(0.2, 4.0), (0.4, 8.0), (0.6, 12.0)]}
    backend._drift_rate_estimator = Estimator()
    backend._calibrator = Calibrator()
    backend._compiler = Compiler()
    backend._session = SimpleNamespace(
        reset_calibration=lambda: None,
    )
    backend._execution_timing = Recorder()
    backend._calibration_correction_ms = 0.0
    backend._calibration_chunks = 0
    backend._last_observed_offsets = None
    # 已施加的速率必须加回测量残差，闭环才不会只抵消一半。
    backend._drift_rate_estimate = 0.002
    backend._drift_rate_max_rate = 0.010

    expected = native_play_module._ExpectedCommand(
        command="c",
        chunk_sequence=7,
        used_offsets=SimpleNamespace(
            down_ms=3.0, up_ms=2.0, move_ms=1.0,
            wait_ms=0.5, interval_ms=0.0,
        ),
        last_in_chunk=True,
    )
    backend._complete_observed_chunk(expected)

    # 一个 chunk 只喂一个中位数点：elapsed 中位数 0.4，漂移中位数 8.0。
    assert backend._drift_rate_estimator.samples == [(0.4, 8.0)]
    assert backend._compiler.rate_corrections == [0.005]
    assert backend._execution_timing.completed == [7]
    assert backend._chunk_drift_points == {}


def test_native_device_emergency_stop_avoids_adb_cleanup(monkeypatch):
    events: list[str] = []

    class Client:
        connected = True

        def publish(self, text):
            events.append(text)
            return True

        def close(self):
            events.append("close")

    class Process:
        def kill(self):
            events.append("kill")

    device = NativeMinitouchDevice("adb", "serial")
    device._client = Client()
    device._process = Process()
    device._closed = False
    device._touch_possible = True
    device._max_contacts = 10
    monkeypatch.setattr(
        device,
        "_run_adb",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("emergency_stop 不得等待 adb")
        ),
    )

    assert device.request_reset() is False
    assert device._reset_thread is not None
    device._reset_thread.join(timeout=1.0)
    assert device.emergency_stop() is True

    assert events[0].splitlines() == ["w 0", "w 0", *(f"u {contact}" for contact in range(10)), "c", "r", "c"]
    assert events[1:] == ["close", "kill"]
    assert device.connected is False


def _ack_release_text(device, text, first_start_ms=10):
    for index, command in enumerate(text.splitlines()):
        device._record_log_line("jlog " + json.dumps({"st": first_start_ms + index * 2,
                                                     "et": first_start_ms + index * 2 + 1,
                                                     "c": 1, "cmd": command}))


def test_native_release_sends_all_ups_before_reset_and_requires_full_sequence():
    published = []
    client = SimpleNamespace(connected=True, publish=lambda text: published.append(text) or True)
    device = NativeMinitouchDevice("adb", "test")
    device._client = client
    device._closed = False
    device._max_contacts = 3
    device._touch_possible = True
    assert device.request_reset() is False
    device._reset_thread.join(timeout=1)
    commands = published[0].splitlines()
    assert commands[-6:] == ["u 0", "u 1", "u 2", "c", "r", "c"]
    device._record_log_line('jlog {"st":1,"et":2,"c":1,"cmd": "r"}')
    assert device.reset_executed is False
    for index, command in enumerate(commands):
        device._record_log_line("jlog " + json.dumps({"st": 10 + index, "et": 11 + index,
                                                     "c": 1, "cmd": command}))
    assert device.reset_executed is True
    assert device.release_diagnostics["release_sequence_confirmed"] is True


@pytest.mark.parametrize('old_command,missing_marker', [('c', False), ('w 0', False), ('w 0', True)])
def test_release_accepts_current_sequence_after_old_line_waited_for_log_lock(old_command, missing_marker):
    device = NativeMinitouchDevice("unused", "unused")
    device._closed = False
    device._max_contacts = 3
    device._touch_possible = True
    old_line_waiting = threading.Event()
    continue_reader = threading.Event()
    published = []

    class ReaderGate:
        def __init__(self):
            self.lock = threading.Lock()
            self.reader = None

        def __enter__(self):
            if threading.current_thread() is self.reader:
                old_line_waiting.set()
                assert continue_reader.wait(1)
            self.lock.acquire()
            return self

        def __exit__(self, *_args):
            self.lock.release()

    gate = ReaderGate()
    device._log_lock = gate
    device._client = SimpleNamespace(connected=True, publish=lambda text: published.append(text) or True)

    def read_in_order():
        device._record_log_line('jlog ' + json.dumps({'st': 1, 'et': 2, 'c': 1, 'cmd': old_command}))
        commands = published[0].splitlines()
        if missing_marker:
            commands.remove('w 0')
        _ack_release_text(device, '\n'.join(commands))

    reader = threading.Thread(target=read_in_order)
    gate.reader = reader
    reader.start()
    try:
        assert old_line_waiting.wait(1)
        assert device.request_reset() is False
        device._reset_thread.join(1)
        assert published and device._release_send_cursor == 0
    finally:
        continue_reader.set()
        reader.join(1)
    assert not reader.is_alive()
    assert device.reset_executed is not missing_marker
    assert device.release_diagnostics["release_sequence_error"] is None


def test_early_receipt_inside_release_chain_is_still_rejected():
    device = NativeMinitouchDevice('unused', 'unused')
    device._closed = False
    device._max_contacts = 3
    sent = []
    device._client = SimpleNamespace(connected=True, publish=lambda text: sent.append(text) or True)
    device.request_reset()
    device._reset_thread.join(1)
    for index, command in enumerate(sent[0].splitlines()):
        received = device._reset_requested_at_s - 1 if index == 3 else time.perf_counter()
        device._record_log_line('jlog ' + json.dumps({'st': index * 2, 'et': index * 2 + 1,
                                                    'c': 1, 'cmd': command}), received_s=received)
    assert not device.reset_executed
    assert device.release_diagnostics['release_sequence_error'] == 'malformed-release-jlog'
    assert device.release_diagnostics['release_rejection_detail'] == 'invalid-jlog-time'
    first_cursor = device.release_diagnostics['release_failure_cursor']
    device._invalidate_release_locked('partial-or-failed-release-send')
    assert device.release_diagnostics['release_sequence_error'] == 'malformed-release-jlog'
    assert device.release_diagnostics['release_failure_cursor'] == first_cursor


def test_release_received_during_remote_cleanup_has_no_obsolete_timeout_error(monkeypatch):
    device = NativeMinitouchDevice("unused", "unused")
    device._closed = False
    device._max_contacts = 3
    device._pid = 1234
    device._spawned = True
    sent = []
    device._client = SimpleNamespace(connected=True, publish=lambda text: sent.append(text) or True,
                                     close=lambda: None)

    def cleanup(*_args, timeout_s):
        device._reset_thread.join(1)
        _ack_release_text(device, sent[0])
        return True

    monkeypatch.setattr(device, "_run_adb_cleanup", cleanup)
    assert device.stop_with_deadline(.1) is True
    assert device.release_diagnostics["release_sequence_confirmed"] is True
    assert device.release_diagnostics["forced_kill_used"] is True
    assert device.last_release_error is None


@pytest.mark.parametrize('tail_command,expected', [(None, False), ('c', True), ('d 0 10 10 50', False)])
def test_final_release_requires_complete_log_tail_after_separate_ack(monkeypatch, tail_command, expected):
    device = NativeMinitouchDevice('unused', 'unused')
    device._closed = False
    device._max_contacts = 3
    device._pid = 1234
    device._spawned = True

    class Client:
        connected = True
        reads = 0

        def publish(self, text):
            _ack_release_text(device, text)
            return True

        def receive(self, *_args):
            self.reads += 1
            if self.reads == 1:
                if tail_command is None:
                    self.connected = False
                return 'jlog {"st":50,"et":51,"c":1,"cmd":"'
            self.connected = False
            return tail_command + '"}\n'

        def close(self):
            self.connected = False

    client = Client()
    device._client = client

    def cleanup(*_args, timeout_s):
        assert device.reset_executed
        device._read_logs(client)
        return True

    monkeypatch.setattr(device, '_run_adb_cleanup', cleanup)
    assert device.stop_with_deadline(.2) is expected
    assert device.release_diagnostics['release_sequence_confirmed'] is expected


@pytest.mark.parametrize("failure", ["single-reset", "missing-up", "missing-commit", "missing-final-commit",
                                     "wrong-order", "late-down", "late-move", "nan", "malformed", "partial-send"])
def test_release_fsm_rejects_incomplete_or_untrusted_receipts(failure):
    device = NativeMinitouchDevice("adb", "test")
    device._closed = False
    device._touch_possible = True
    device._max_contacts = 3
    def publish(text):
        commands = text.splitlines()
        if failure == "single-reset":
            commands = ["r"]
        elif failure == "missing-up":
            commands.remove("u 2")
        elif failure == "missing-commit":
            del commands[-3]
        elif failure == "missing-final-commit":
            commands.pop()
        elif failure == "wrong-order":
            commands[2], commands[3] = commands[3], commands[2]
        elif failure in {"late-down", "late-move"}:
            commands += ["d 2 10 10 50" if failure == "late-down" else "m 2 10 10 50"]
        for index, command in enumerate(commands):
            row = "jlog " + json.dumps({"st": index * 2, "et": index * 2 + 1, "c": 1, "cmd": command})
            if index == 2 and failure == "nan":
                row = row.replace('"st": 4', '"st": NaN')
            elif index == 2 and failure == "malformed":
                row += " broken"
            device._record_log_line(row)
        return failure != "partial-send"
    device._client = SimpleNamespace(connected=True, publish=publish)
    assert device.request_reset() is False
    device._reset_thread.join(timeout=1)
    assert device.reset_executed is False
    assert device._touch_possible is True
    assert device.release_diagnostics["release_sequence_confirmed"] is False


@pytest.mark.parametrize("max_contacts", [0, -1, 11, 3.0, True, None])
def test_release_without_valid_contact_handshake_cannot_send_or_confirm(max_contacts):
    calls = []
    device = NativeMinitouchDevice("adb", "test")
    device._closed = False
    device._touch_possible = True
    device._max_contacts = max_contacts
    device._client = SimpleNamespace(connected=True, publish=lambda text: calls.append(text) or True)
    assert device.request_reset() is False
    assert calls == []
    assert device.reset_executed is False
    assert device.release_diagnostics["release_sequence_error"] == "invalid-contact-handshake"


def test_release_allows_normal_queue_drain_but_prevents_prefix_reuse_and_late_publication():
    device = NativeMinitouchDevice("adb", "test")
    device._closed = False
    device._touch_possible = True
    device._max_contacts = 3
    published = []
    def publish(text):
        published.append(text)
        _ack_release_text(device, "d 1 20 20 50\nm 1 25 25 50\nu 1\nc\nw 0\nc\nr\n", 0)
        _ack_release_text(device, text, 20)
        return True
    device._client = SimpleNamespace(connected=True, publish=publish)
    assert device.request_reset() is False
    device._reset_thread.join(timeout=1)
    assert device.reset_executed is True
    with pytest.raises(RuntimeError, match="发布已封闭"):
        device.publish("d 2 10 10 50\nc\n")
    assert len(published) == 1
    _ack_release_text(device, "d 2 10 10 50\n", 50)
    assert device.reset_executed is False
    assert device._reset_executed_event.is_set() is False


def test_release_send_and_normal_publish_are_serial_and_nonblocking_request():
    entered = threading.Event()
    continue_send = threading.Event()
    calls = []
    device = NativeMinitouchDevice("adb", "test")
    device._closed = False
    device._max_contacts = 3
    def publish(text):
        calls.append(text)
        if text.startswith("d "):
            entered.set()
            assert continue_send.wait(timeout=1)
        else:
            _ack_release_text(device, text)
        return True
    device._client = SimpleNamespace(connected=True, publish=publish)
    normal = threading.Thread(target=lambda: device.publish("d 1 20 20 50\nc\n"))
    normal.start()
    assert entered.wait(timeout=1)
    started = time.perf_counter()
    assert device.request_reset() is False
    assert time.perf_counter() - started < .05
    assert len(calls) == 1
    continue_send.set()
    normal.join(timeout=1)
    device._reset_thread.join(timeout=1)
    assert len(calls) == 2
    assert device.reset_executed is True


def test_reserved_release_marker_cannot_be_queued_by_normal_publish():
    device = NativeMinitouchDevice("adb", "test")
    with pytest.raises(RuntimeError, match="保留"):
        device.publish("w 0\nw 0\nc\n")
    device._closed = False
    device._client = SimpleNamespace(connected=True, publish=lambda text: True)
    device.publish("w 0\n")
    with pytest.raises(RuntimeError, match="跨批次"):
        device.publish("w 0\nc\n")


@pytest.mark.parametrize("missing_marker", [False, True])
def test_single_queued_zero_wait_cannot_supply_a_missing_release_marker(missing_marker):
    device = NativeMinitouchDevice("adb", "test")
    device._closed = False
    device._max_contacts = 3
    device._touch_possible = True
    published = []
    def publish(text):
        published.append(text)
        if text != "w 0\n":
            assert text.startswith("w 1\nw 0\nw 0\n")
            _ack_release_text(device, "w 0\n", 0)
            commands = text.splitlines()
            if missing_marker:
                commands.remove("w 0")
            _ack_release_text(device, "\n".join(commands), 10)
        return True
    device._client = SimpleNamespace(connected=True, publish=publish)
    device.publish("w 0\n")
    assert device.request_reset() is False
    device._reset_thread.join(timeout=1)
    assert device.reset_executed is (not missing_marker)
    assert published[-1].splitlines().count("c") == 2


def test_old_reader_generation_cannot_confirm_current_release():
    device = NativeMinitouchDevice("adb", "test")
    device._closed = False
    device._max_contacts = 3
    device._touch_possible = True
    device._reset_generation = 1
    old_rows = "\n".join("jlog " + json.dumps({"st": index * 2, "et": index * 2 + 1,
                                               "c": 1, "cmd": command})
                          for index, command in enumerate(["w 0", "w 0", "u 0", "u 1", "u 2", "c", "r", "c"])) + "\n"
    current = SimpleNamespace(connected=True, publish=lambda text: True)
    class OldClient:
        connected = True
        def receive(self, *args):
            device._reset_generation = 2
            device._client = current
            assert device.request_reset() is False
            device._reset_thread.join(timeout=1)
            return old_rows
    old = OldClient()
    device._client = old
    device._read_logs(old, 1)
    assert device.reset_executed is False
    assert device._log_sequence == 0
    device._record_log_line(old_rows.splitlines()[0], source_generation=1, source_client=old)
    assert device._log_sequence == 0
    device._observe_reset_execution(1, old_rows.splitlines()[0], time.perf_counter(), 1)
    assert device._release_match_index == 0


def test_same_received_batch_late_down_prevents_even_transient_release_ack():
    device = NativeMinitouchDevice("adb", "test")
    device._closed = False
    device._max_contacts = 3
    device._touch_possible = True
    sent = []
    class Client:
        connected = True
        def publish(self, text):
            sent.append(text)
            return True
        def receive(self, *args):
            self.connected = False
            commands = sent[0].splitlines() + ["d 2 10 10 50"]
            return "\n".join("jlog " + json.dumps({"st": index * 2, "et": index * 2 + 1,
                                                   "c": 1, "cmd": command})
                              for index, command in enumerate(commands)) + "\n"
    device._client = Client()
    assert device.request_reset() is False
    device._reset_thread.join(timeout=1)
    acknowledgements = []
    original_set = device._reset_executed_event.set
    device._reset_executed_event.set = lambda: acknowledgements.append(True) or original_set()
    device._read_logs(device._client, device._reset_generation)
    assert acknowledgements == []
    assert device.reset_executed is False
    assert device.release_diagnostics["release_sequence_error"] == "late-touch-after-release"


def test_split_tcp_tail_after_release_cannot_be_hidden_by_early_ack():
    device = NativeMinitouchDevice("adb", "test")
    device._closed = False
    device._max_contacts = 3
    device._touch_possible = True
    sent = []
    class Client:
        connected = True
        reads = 0
        def publish(self, text):
            sent.append(text)
            return True
        def receive(self, *args):
            self.reads += 1
            if self.reads == 1:
                commands = sent[0].splitlines()
                return "\n".join("jlog " + json.dumps({"st": index * 2, "et": index * 2 + 1,
                                                       "c": 1, "cmd": command})
                                  for index, command in enumerate(commands)) + '\njlog {"st":30,"et":31,"c":1,"cmd": "d 2'
            assert not device.reset_executed
            assert not device._reset_executed_event.is_set()
            self.connected = False
            return ' 10 10 50"}\n'
    device._client = Client()
    assert device.request_reset() is False
    device._reset_thread.join(timeout=1)
    device._read_logs(device._client, device._reset_generation)
    assert device.reset_executed is False
    assert device.release_diagnostics["release_sequence_error"] == "late-touch-after-release"


@requires_native
@pytest.mark.parametrize("held", ["hold", "flick", "partial"])
def test_backend_cancel_releases_type_b_contacts_with_real_device_fsm(monkeypatch, held):
    enabled, committed, pending = set(), set(), {}
    published = []
    device = NativeMinitouchDevice("adb", "test")
    device._closed = False
    device._max_contacts = 10
    device._max_x, device._max_y = 1280, 720
    class Client:
        connected = True
        device_ms = 1000.0
        fail_next = False
        def publish(self, text):
            published.append(text)
            partial = self.fail_next
            self.fail_next = False
            commands = text.splitlines()[:2] if partial else text.splitlines()
            for command in commands:
                words = command.split()
                if words[0] == "d":
                    contact = int(words[1])
                    enabled.add(contact)
                    pending[contact] = True
                elif words[0] == "u":
                    contact = int(words[1])
                    if contact in enabled:
                        enabled.remove(contact)
                        pending[contact] = False
                elif words[0] == "c":
                    for contact, down in pending.items():
                        (committed.add if down else committed.discard)(contact)
                    pending.clear()
                elif words[0] == "r":
                    # 对照已匹配 Type-B 源码：reset 本身只清 enabled，不生成 tracking-id UP。
                    enabled.clear()
                row = {"st": self.device_ms, "et": self.device_ms + .1, "c": .1, "cmd": command}
                device._record_log_line("jlog " + json.dumps(row))
                self.device_ms += .2
            return not partial
        def close(self):
            self.connected = False
    device._client = Client()
    monkeypatch.setattr(device, "start", lambda **kwargs: None)
    monkeypatch.setattr(device, "_run_adb_cleanup", lambda *args, **kwargs: pytest.fail("离线不应调用 ADB"))
    backend = NativeMinitouchBackend(CHART_306, adb_path="adb", serial="test", device=device, require_probe=False)
    backend.arm()
    assert backend.wait_until_ready(1)
    # 注入已有 HOLD、FLICK 或部分发送的状态，验证真正的 cancel→device FSM→session ACK 链。
    enabled.add(5)
    committed.add(5)
    if held == "flick":
        enabled.add(7)
        committed.add(7)
    device._touch_possible = True
    if held == "partial":
        device._client.fail_next = True
        with pytest.raises(RuntimeError, match="publish 失败"):
            device.publish("d 5 100 100 50\nc\nw 20\n")
    # 模拟 photogate 已冻结首拍，使用实际 C++ 发布与运行中取消回执链。
    backend._state = "ready"
    backend.start(time.perf_counter() + .020)
    backend.stop()
    report = backend.report()
    assert report["release_confirmed"] is True
    assert report["release_sequence_confirmed"] is True
    assert report["release_scope"] == "minitouch-protocol-and-cleanup"
    assert report["session_state"] == "cancelled"
    assert enabled == committed == set()
    assert published[-1].splitlines()[-13:] == [*(f"u {contact}" for contact in range(10)), "c", "r", "c"]


def test_native_device_log_cursor_preserves_identical_jlog_rows():
    device = NativeMinitouchDevice("adb", "serial")
    repeated = 'jlog {"st":1,"et":2,"c":1,"cmd": "c"}'

    device._record_log_line(repeated)
    device._record_log_line(repeated)

    cursor, rows = device.logs_since(0)
    assert cursor == 2
    assert rows == [repeated, repeated]
    assert device.logs_since(cursor) == (cursor, [])


def test_native_device_log_records_keep_receive_clock_for_probe():
    device = NativeMinitouchDevice("adb", "serial")
    row = 'jlog {"st":1,"et":2,"c":1,"cmd": "w 0"}'
    device._record_log_line(row, received_s=123.456)

    cursor, records = device.log_records_since(0)

    assert cursor == 1
    assert records == [(row, 123.456)]


def test_native_device_exposes_last_publish_diagnostics():
    class Client:
        last_publish_diagnostics = {
            "payload_bytes": 123,
            "send_calls": 2,
            "sent_bytes": 123,
            "success": True,
        }

    device = NativeMinitouchDevice("adb", "serial")
    assert device.last_publish_diagnostics is None
    device._client = Client()

    assert device.last_publish_diagnostics == {
        "payload_bytes": 123,
        "send_calls": 2,
        "sent_bytes": 123,
        "success": True,
    }


def test_native_first_chunk_pipeline_distinguishes_host_send_and_device_gaps(
    monkeypatch,
):
    class Clock:
        def __init__(self):
            self.value = 100.0

        def __call__(self):
            return self.value

        def advance(self, seconds):
            self.value += float(seconds)

    clock = Clock()

    class Offsets:
        down_ms = 0.0
        up_ms = 0.0
        move_ms = 0.0
        wait_ms = 0.0
        interval_ms = 0.0

    class Compiler:
        offsets = Offsets()

        def compile(self, *args):
            clock.advance(0.012)
            return [
                "c\n",
                "w 40\n",
                "d 0 340 590 50\n",
                "c\n",
            ]

        def execution_receipts(self):
            clock.advance(0.006)
            return [{
                "line_index": 2,
                "planned_engine_s": 100.5,
                "action_token": 1,
                "command": "d",
            }]

    class Device:
        def __init__(self):
            self.last_publish_diagnostics = None
            self._records = []

        def publish(self, payload):
            clock.advance(0.040)
            send_end_s = clock()
            self.last_publish_diagnostics = {
                "payload_bytes": len(payload.encode("utf-8")),
                "send_calls": 3,
                "sent_bytes": len(payload.encode("utf-8")),
                "success": True,
            }
            # 设备首命令映射回宿主时钟后，比 socket send 返回晚 50ms。
            start_ms = (send_end_s + 0.050 - 90.0) * 1000.0
            first_event = {
                "st": start_ms,
                "et": start_ms + 0.2,
                "c": 0.2,
                "cmd": "c",
            }
            wait_event = {
                "st": start_ms + 0.2,
                "et": start_ms + 41.7,
                "c": 41.5,
                "cmd": "w 40",
            }
            self._records = [
                (
                    "jlog " + json.dumps(first_event),
                    send_end_s + 0.060,
                ),
                (
                    "jlog " + json.dumps(wait_event),
                    send_end_s + 0.102,
                ),
            ]

        def log_records_since(self, cursor):
            return len(self._records), self._records[cursor:]

    class Session:
        def observe_minitouch_log(self, event):
            return None

        def report(self):
            return {"state": "running"}

    backend = object.__new__(NativeMinitouchBackend)
    backend._clock = clock
    backend._compiler = Compiler()
    backend._receipt_reader = backend._compiler.execution_receipts
    backend._config = {"judgement_y": 590.0}
    backend._published_action_tokens = set()
    backend._expected_commands = native_play_module.deque()
    backend._published_commands = 0
    backend._observed_commands = 0
    backend._final_chunk_published = False
    backend._final_window_end_s = None
    backend._publish_error = None
    backend._device = Device()
    backend._first_chunk_pipeline_lock = threading.Lock()
    backend._first_chunk_pipeline = backend._new_first_chunk_pipeline()
    backend._apply_touch_surface_mapping = lambda commands: (
        clock.advance(0.008) or commands
    )

    action = {
        "kind": "down",
        "due_s": 100.5,
        "lane": 1,
        "contact": 0,
        "target_x": 340.0,
        "flick_direction": 0,
        "note_index": 1,
    }
    assert backend._publish_chunk({
        "sequence": 1,
        "session_current_s": 99.990,
        "window_start_s": 100.0,
        "window_end_s": 100.7,
        "actions": [{"action": action, "engine_due_s": 100.5}],
        "future_down_reservations": [],
        "final_chunk": False,
    })

    backend._log_cursor = 0
    backend._playback_observation_started = True
    backend._observation_cancelled = False
    backend._last_device_start_ms = None
    backend._last_device_end_ms = None
    backend._observation_error = None
    backend._require_probe = True
    backend._device_clock_offset_s = 90.0
    backend._clock_basis = "probe-midpoint"
    backend._clock_uncertainty_ms = 0.5
    backend._calibrator = SimpleNamespace(observe=lambda event: None)
    backend._session = Session()
    backend._session_report = {}
    backend._first_action_anchor_s = 100.5
    backend._execution_timing = native_play_module._ExecutionTimingTrace()
    backend._drift_rate_estimator = None
    backend._observation_complete = threading.Event()
    monkeypatch.setattr(
        native_engine,
        "parse_minitouch_log",
        lambda line: {
            "start_ms": json.loads(line[5:])["st"],
            "end_ms": json.loads(line[5:])["et"],
            "cost_ms": json.loads(line[5:])["c"],
            "command": json.loads(line[5:])["cmd"],
        },
    )
    backend._observe_new_logs()

    pipeline = backend._first_chunk_pipeline_report()
    assert pipeline["sequence"] == 1
    assert pipeline["payload_bytes"] == pipeline["sent_bytes"]
    assert pipeline["send_calls"] == 3
    assert pipeline["first_jlog_command"] == "c"
    assert pipeline["first_wait_jlog_command"] == "w 40"
    assert pipeline["first_wait_requested_ms"] == 40.0
    assert pipeline["durations_ms"] == pytest.approx({
        "session_current_to_callback_entry": 10.0,
        "host_build": 26.0,
        "socket_send": 40.0,
        "socket_send_end_to_first_jlog_start": 50.0,
        "first_jlog_start_to_end": 0.2,
        "first_wait_actual": 41.5,
        "first_wait_error": 1.5,
    })


def test_native_timing_trial_applies_first_start_delay_once():
    class Compiler:
        def __init__(self):
            self.residuals = []

        def add_residual_ms(self, value):
            self.residuals.append(value)

    backend = object.__new__(NativeMinitouchBackend)
    backend._compiler = Compiler()
    backend._timing_trial_enabled = True
    backend._clock_basis = "probe-midpoint"
    backend._clock_uncertainty_ms = 0.5
    backend._startup_timing_trial_lock = threading.Lock()
    backend._startup_timing_trial = {
        "enabled": True,
        "observed_delay_ms": None,
        "correction_ms": 0.0,
        "reason": "pending",
    }
    backend._startup_timing_trial_attempted = False

    backend._maybe_apply_startup_timing_trial(10.050, 10.000)
    backend._maybe_apply_startup_timing_trial(10.050, 10.000)

    assert backend._compiler.residuals == [pytest.approx(50.0)]
    assert backend._startup_timing_trial_report() == {
        "enabled": True,
        "observed_delay_ms": pytest.approx(50.0),
        "correction_ms": pytest.approx(50.0),
        "reason": "applied",
    }


@pytest.mark.parametrize(
    "mapped_start_s, uncertainty_ms, expected_reason",
    [
        (10.007, 0.5, "delay-below-8ms"),
        (10.061, 0.5, "delay-over-60ms"),
        (float("nan"), 0.5, "missing-first-window-mapping"),
        (10.050, float("nan"), "clock-uncertainty-over-1ms"),
        (10.050, -0.001, "clock-uncertainty-over-1ms"),
        (10.050, 1.001, "clock-uncertainty-over-1ms"),
    ],
)
def test_native_timing_trial_rejects_invalid_startup_evidence(
    mapped_start_s,
    uncertainty_ms,
    expected_reason,
):
    class Compiler:
        def __init__(self):
            self.residuals = []

        def add_residual_ms(self, value):
            self.residuals.append(value)

    backend = object.__new__(NativeMinitouchBackend)
    backend._compiler = Compiler()
    backend._timing_trial_enabled = True
    backend._clock_basis = "probe-midpoint"
    backend._clock_uncertainty_ms = uncertainty_ms
    backend._startup_timing_trial_lock = threading.Lock()
    backend._startup_timing_trial = {
        "enabled": True,
        "observed_delay_ms": None,
        "correction_ms": 0.0,
        "reason": "pending",
    }
    backend._startup_timing_trial_attempted = False

    backend._maybe_apply_startup_timing_trial(mapped_start_s, 10.000)

    assert backend._compiler.residuals == []
    assert backend._startup_timing_trial_report()["reason"] == expected_reason


def test_native_backend_fails_closed_on_jlog_command_mismatch(monkeypatch):
    class Device:
        def logs_since(self, cursor):
            assert cursor == 0
            return 1, ['jlog {"cmd": "u 9"}']

    backend = object.__new__(NativeMinitouchBackend)
    backend._device = Device()
    backend._log_cursor = 0
    backend._clock = lambda: 10.0
    backend._playback_observation_started = True
    backend._observation_cancelled = False
    backend._observation_error = None
    backend._last_device_start_ms = None
    backend._last_device_end_ms = None
    backend._expected_commands = native_play_module.deque([
        native_play_module._ExpectedCommand(
            command="c",
            chunk_sequence=7,
        )
    ])
    monkeypatch.setattr(
        native_engine,
        "parse_minitouch_log",
        lambda line: {
            "start_ms": 1.0,
            "end_ms": 1.1,
            "cost_ms": 0.1,
            "command": "u 9",
        },
    )

    with pytest.raises(RuntimeError, match="命令失配"):
        backend._observe_new_logs()
    assert backend._observation_error is not None


@pytest.mark.parametrize(
    ("event", "last_start_ms", "last_end_ms", "reason"),
    [
        (
            {
                "start_ms": float("nan"),
                "end_ms": 1.0,
                "cost_ms": 0.1,
                "command": "c",
            },
            None,
            None,
            "非有限",
        ),
        (
            {
                "start_ms": 2.0,
                "end_ms": 1.0,
                "cost_ms": 0.1,
                "command": "c",
            },
            None,
            None,
            "时间范围无效",
        ),
        (
            {
                "start_ms": 1.0,
                "end_ms": 1.1,
                "cost_ms": -0.1,
                "command": "c",
            },
            None,
            None,
            "时间范围无效",
        ),
        (
            {
                "start_ms": 1.0,
                "end_ms": 1.1,
                "cost_ms": 0.1,
                "command": "c",
            },
            2.0,
            None,
            "时钟倒退",
        ),
        (
            {
                "start_ms": 1.5,
                "end_ms": 1.6,
                "cost_ms": 0.1,
                "command": "c",
            },
            1.0,
            2.0,
            "命令发生重叠",
        ),
    ],
)
def test_native_backend_rejects_invalid_jlog_timing(
    monkeypatch, event, last_start_ms, last_end_ms, reason
):
    class Device:
        def logs_since(self, cursor):
            return 1, ["jlog invalid"]

    backend = object.__new__(NativeMinitouchBackend)
    backend._device = Device()
    backend._log_cursor = 0
    backend._clock = lambda: 10.0
    backend._playback_observation_started = True
    backend._observation_cancelled = False
    backend._observation_error = None
    backend._last_device_start_ms = last_start_ms
    backend._last_device_end_ms = last_end_ms
    backend._expected_commands = native_play_module.deque([
        native_play_module._ExpectedCommand(
            command="c",
            chunk_sequence=1,
        )
    ])
    monkeypatch.setattr(
        native_engine, "parse_minitouch_log", lambda line: dict(event)
    )

    with pytest.raises(RuntimeError, match=reason):
        backend._observe_new_logs()


def test_native_device_log_cursor_detects_ring_buffer_overflow():
    device = NativeMinitouchDevice("adb", "serial")
    for index in range(4097):
        device._record_log_line(
            'jlog {"st":0,"et":0,"c":0,"cmd": "c"}'
        )

    with pytest.raises(RuntimeError, match="队列已溢出"):
        device.logs_since(0)


def test_native_device_emergency_stop_reports_local_close_failure():
    class BrokenClient:
        connected = True

        def close(self):
            raise OSError("simulated close failure")

    device = NativeMinitouchDevice("adb", "serial")
    device._client = BrokenClient()

    assert device.emergency_stop() is False
    assert device.connected is False
    assert device._client is not None


def test_native_device_stop_requires_bounded_remote_pid_evidence(monkeypatch):
    class Client:
        connected = True

        def publish(self, text):
            _ack_release_text(device, text)
            return True

        def close(self):
            return None

    class Process:
        def kill(self):
            return None

        def wait(self, timeout):
            assert timeout <= 0.05
            return 0

    device = NativeMinitouchDevice("adb", "serial")
    device._closed = False
    device._spawned = True
    device._pid = 2468
    device._port = 13579
    device._client = Client()
    device._process = Process()
    device._touch_possible = True
    device._max_contacts = 10
    cleanup_calls: list[tuple[str, ...]] = []

    def cleanup(*args, timeout_s):
        assert timeout_s > 0
        cleanup_calls.append(tuple(args))
        return True

    monkeypatch.setattr(
        native_engine,
        "parse_minitouch_log",
        lambda line: {
            "command": json.loads(line[5:])["cmd"],
            "start_ms": 1.0,
            "end_ms": 2.0,
            "cost_ms": 1.0,
        },
    )
    monkeypatch.setattr(device, "_run_adb_cleanup", cleanup)

    assert device.stop_with_deadline(0.5) is True
    assert device.last_reset_sent is True
    assert device._pid is None
    assert device._client is None
    assert device._process is None
    assert cleanup_calls[0][0] == "shell"
    assert cleanup_calls[1] == ("forward", "--remove", "tcp:13579")

    failed = NativeMinitouchDevice("adb", "serial")
    failed._spawned = True
    failed._pid = 9753
    monkeypatch.setattr(
        failed,
        "_run_adb_cleanup",
        lambda *args, timeout_s: False,
    )

    assert failed.stop_with_deadline(0.01) is False
    assert failed._pid == 9753
    assert "未确认退出" in str(failed.last_release_error)

    no_pid = NativeMinitouchDevice("adb", "serial")
    no_pid._spawned = True
    no_pid_calls: list[tuple[str, ...]] = []

    def no_pid_cleanup(*args, timeout_s):
        assert timeout_s > 0
        no_pid_calls.append(tuple(args))
        return True

    monkeypatch.setattr(no_pid, "_run_adb_cleanup", no_pid_cleanup)
    assert no_pid.stop_with_deadline(0.1) is False
    assert no_pid._spawned is False
    assert no_pid._socket_name in no_pid_calls[0][1]

    forward_warning = NativeMinitouchDevice("adb", "serial")
    forward_warning._spawned = True
    forward_warning._pid = 8642
    forward_warning._port = 24680
    forward_warning._closed = False
    forward_warning._max_contacts = 3
    forward_warning._client = SimpleNamespace(
        connected=True,
        publish=lambda text: _ack_release_text(forward_warning, text) or True,
        close=lambda: None,
    )
    monkeypatch.setattr(
        forward_warning,
        "_run_adb_cleanup",
        lambda *args, timeout_s: args[0] == "shell",
    )
    assert forward_warning.stop_with_deadline(0.1) is True
    assert "ADB forward" in str(forward_warning.last_release_error)


def test_native_device_release_waits_for_current_reset_execution(monkeypatch):
    events: list[str] = []

    class Client:
        connected = True

        def publish(self, text):
            events.append(f"publish:{text.strip()}")
            if text.endswith("c\nr\nc\n"):
                def acknowledge():
                    time.sleep(0.03)
                    events.append("ack:release")
                    _ack_release_text(device, text)

                threading.Thread(target=acknowledge, daemon=True).start()
            return True

        def close(self):
            events.append("close")
            self.connected = False

    class Process:
        def kill(self):
            events.append("kill")

        def wait(self, timeout):
            return 0

    device = NativeMinitouchDevice("adb", "serial")
    device._closed = False
    device._spawned = True
    device._pid = 2468
    device._client = Client()
    device._process = Process()
    device._touch_possible = True
    device._max_contacts = 10
    monkeypatch.setattr(
        native_engine,
        "parse_minitouch_log",
        lambda line: {
            "command": json.loads(line[5:])["cmd"],
            "start_ms": 1.0,
            "end_ms": 2.0,
            "cost_ms": 1.0,
        },
    )
    monkeypatch.setattr(
        device, "_run_adb_cleanup", lambda *args, timeout_s: True
    )

    assert device.stop_with_deadline(1.0) is True
    diagnostics = device.release_diagnostics
    assert diagnostics["reset_requested"] is True
    assert diagnostics["reset_sent"] is True
    assert diagnostics["reset_executed"] is True
    assert diagnostics["reset_execution_latency_ms"] >= 20.0
    assert diagnostics["release_proof"] == "current-release-sequence-jlog-and-cleanup"
    assert diagnostics["release_sequence_confirmed"] is True
    assert diagnostics["release_contacts"] == list(range(10))
    assert diagnostics["forced_kill_used"] is False
    assert events.index("ack:release") < events.index("close")


def test_native_backend_acknowledges_cancel_only_after_reset_execution():
    class Device:
        reset_executed = False

    class Session:
        def __init__(self):
            self.acknowledgements = 0
            self.state = "cancelling"

        def poll(self):
            return self.state

        def acknowledge_reset(self):
            self.acknowledgements += 1
            self.state = "cancelled"
            return True

        def report(self):
            return {"state": self.state}

    backend = object.__new__(NativeMinitouchBackend)
    backend._device = Device()
    backend._session = Session()
    backend._session_state = "cancelling"
    backend._session_report = {}
    backend._session_terminal = threading.Event()
    backend._final_chunk_published = False
    backend._expected_commands = []
    backend._observe_new_logs = lambda: None

    backend._drive_session()
    assert backend._session.acknowledgements == 0
    assert backend._session_state == "cancelling"
    assert backend._session_terminal.is_set() is False

    backend._device.reset_executed = True
    backend._drive_session()
    assert backend._session.acknowledgements == 1
    assert backend._session_state == "cancelled"
    assert backend._session_terminal.is_set() is True


def test_native_stop_waits_for_owner_cancel_ack_before_shutdown():
    events: list[str] = []
    delayed_poll_entered = threading.Event()

    class Device:
        reset_executed = False
        last_release_error = None

        @property
        def release_diagnostics(self):
            return {
                "reset_requested": True,
                "reset_sent": True,
                "reset_executed": self.reset_executed,
                "reset_execution_latency_ms": 10.0,
                "release_proof": "current-reset-jlog-and-cleanup",
                "forced_kill_used": False,
            }

        def stop_with_deadline(self, timeout_s):
            assert timeout_s > 0
            assert delayed_poll_entered.wait(timeout=0.2)
            time.sleep(0.01)
            events.append("reset_ack")
            self.reset_executed = True
            return True

    class Session:
        def __init__(self):
            self.state = "running"
            self._cancelled_polls = 0

        def cancel(self, reason):
            assert reason == "engine-stop"
            events.append("cancel")
            self.state = "cancelling"
            return True

        def poll(self):
            if self.state == "cancelling":
                self._cancelled_polls += 1
                if self._cancelled_polls == 2:
                    delayed_poll_entered.set()
                    # 固定跨过旧实现的 20ms 猜测窗口，模拟 owner 调度延迟。
                    time.sleep(0.06)
            return self.state

        def acknowledge_reset(self):
            assert device.reset_executed is True
            events.append("session_ack")
            self.state = "cancelled"
            return True

        def report(self):
            return {"state": self.state}

    device = Device()

    class RecordingQueue(queue.Queue):
        def put(self, item, *args, **kwargs):
            if item[0] == "shutdown":
                events.append("shutdown")
            return super().put(item, *args, **kwargs)

    backend = object.__new__(NativeMinitouchBackend)
    backend._device = device
    backend._session = Session()
    backend._state = "running"
    backend._session_state = "running"
    backend._session_report = {}
    backend._session_terminal = threading.Event()
    backend._publisher_poll_s = 0.020
    backend._owner_commands = RecordingQueue()
    backend._publisher_thread = None
    backend._publisher_error = None
    backend._publish_error = None
    backend._device_error = None
    backend._observation_error = None
    backend._release_error = None
    backend._cleanup_warning = None
    backend._device_thread = None
    backend._device_cleanup_lock = threading.Lock()
    backend._device_start_commit_lock = threading.Lock()
    backend._device_start_cancel = threading.Event()
    backend._final_chunk_published = False
    backend._expected_commands = []
    backend._published_action_tokens = set()
    backend._observed_action_tokens = set()
    backend._observation_complete = threading.Event()
    backend._observe_new_logs = lambda: None
    backend._run_id = "owner-reset-ack-regression"
    backend.report = lambda: {
        "planned": 1,
        "sent": 1,
        "executed": 0,
        "chunks": 1,
        "executed_observation_complete": False,
        "underflows": 0,
        "release_confirmed": backend._release_confirmed is True,
    }

    backend._publisher_thread = threading.Thread(
        target=backend._publisher_loop,
        name="native-owner-reset-test",
        daemon=True,
    )
    backend._publisher_thread.start()

    backend.stop()

    assert "session_ack" in events
    assert events.index("reset_ack") < events.index("session_ack")
    assert events.index("session_ack") < events.index("shutdown")
    assert backend._session_state == "cancelled"
    assert backend._state == "cancelled"
    assert backend._release_confirmed is True
    assert backend._publisher_error is None
    assert backend._publish_error is None


def test_native_device_old_reset_ack_does_not_confirm_current_release(
    monkeypatch,
):
    class Client:
        connected = True

        def publish(self, text):
            return True

        def close(self):
            self.connected = False

    device = NativeMinitouchDevice("adb", "serial")
    device._record_log_line(
        'jlog {"st":1,"et":2,"c":1,"cmd":"r"}'
    )
    device._closed = False
    device._spawned = True
    device._pid = 9753
    device._client = Client()
    device._touch_possible = True
    device._max_contacts = 10
    monkeypatch.setattr(
        native_engine,
        "parse_minitouch_log",
        lambda line: {
            "command": json.loads(line[5:])["cmd"],
            "start_ms": 1.0,
            "end_ms": 2.0,
            "cost_ms": 1.0,
        },
    )
    monkeypatch.setattr(
        device, "_run_adb_cleanup", lambda *args, timeout_s: True
    )

    assert device.stop_with_deadline(0.05) is False
    diagnostics = device.release_diagnostics
    assert diagnostics["reset_sent"] is True
    assert diagnostics["reset_executed"] is False
    assert diagnostics["release_proof"] == "reset-execution-unconfirmed"
    assert diagnostics["forced_kill_used"] is True
    assert "本轮 reset" in str(device.last_release_error)


@pytest.mark.parametrize("receipt", ["complete", "missing-final-commit", "late-down", "send-failed", "timeout"])
def test_native_probe_only_generation_requires_complete_release(monkeypatch, receipt):
    device = NativeMinitouchDevice("adb", "serial")
    device._reset_generation = 1
    device._closed = False
    device._max_contacts = 3
    published = []

    def publish(text):
        published.append(text)
        if receipt == "send-failed":
            return False
        if receipt == "timeout":
            return True
        commands = text.splitlines()
        if receipt == "missing-final-commit":
            commands.pop()
        elif receipt == "late-down":
            commands.append("d 0 10 10 50")
        _ack_release_text(device, "\n".join(commands))
        return True

    device._client = SimpleNamespace(connected=True, publish=publish, close=lambda: None)
    monkeypatch.setattr(device, "_run_adb_cleanup", lambda *args, timeout_s: True)
    assert device.stop_with_deadline(0.1) is (receipt == "complete")
    assert published[0].splitlines() == ["w 0", "w 0", "u 0", "u 1", "u 2", "c", "r", "c"]
    assert device.release_diagnostics["release_sequence_confirmed"] is (receipt == "complete")


def test_native_device_stop_deadline_survives_blocked_reset_and_log_lock(
    monkeypatch,
):
    class BlockingClient:
        connected = True

        def __init__(self):
            self.publish_entered = threading.Event()
            self.release_publish = threading.Event()

        def publish(self, text):
            self.publish_entered.set()
            self.release_publish.wait(timeout=2.0)
            return True

        def close(self):
            self.connected = False

    client = BlockingClient()
    device = NativeMinitouchDevice("adb", "serial")
    device._closed = False
    device._spawned = True
    device._pid = 1234
    device._client = client
    device._touch_possible = True
    device._max_contacts = 10
    monkeypatch.setattr(
        device,
        "_run_adb_cleanup",
        lambda *args, timeout_s: True,
    )

    started = time.monotonic()
    assert device.stop_with_deadline(0.05) is False
    elapsed = time.monotonic() - started
    assert elapsed < 0.15
    assert client.publish_entered.is_set()
    assert device.release_diagnostics["forced_kill_used"] is True
    client.release_publish.set()

    locked = NativeMinitouchDevice("adb", "serial")
    locked._log_lock.acquire()
    try:
        started = time.monotonic()
        # 没有建立触点时清理不需要等待诊断内存锁，更不能等待诊断磁盘。
        assert locked.stop_with_deadline(0.05) is False
        elapsed = time.monotonic() - started
    finally:
        locked._log_lock.release()
    assert elapsed < 0.15


def test_profile_store_defaults_native_realtime_off(tmp_path):
    from agent.realtime.profile_store import RealtimeProfileStore

    store = RealtimeProfileStore(tmp_path)
    options = store.runtime_options()
    assert options["native_realtime_enabled"] is False


@requires_native
def test_sync_sparse_hold_opening_locks_with_anchor():
    # 模拟 Bestdori 165 开场：只有两个 hold head，靠 GO 锚点 + 序列验证锁定。
    chart_json = json.dumps([
        {"type": "BPM", "bpm": 120, "beat": 0},
        {"type": "Long", "connections": [
            {"lane": 0, "beat": 8.0}, {"lane": 0, "beat": 10.333},
        ]},
        {"type": "Long", "connections": [
            {"lane": 4, "beat": 8.0}, {"lane": 4, "beat": 10.333},
        ]},
        {"type": "Single", "lane": 1, "beat": 12.0},
    ])
    module = native_engine._module
    timeline = module.ChartTimeline.from_json(chart_json)
    sync = module.SongClockSynchronizer(timeline, {
        "min_samples_with_anchor": 2,
        "max_mad_s": 0.10,
    })
    sync.set_anchor(5.30, 0.5)
    sync.observe(0, "hold", 9.30)
    assert sync.state()["status"] == "pending"  # 只有一条证据不够。
    sync.observe(4, "hold", 9.44)
    state = sync.state()
    assert state["status"] == "locked"
    assert abs(state["offset_s"] - (-5.30)) < 0.25
    assert state["samples"] == 2
    assert state["lanes"] == 2


@requires_native
def test_sync_wrong_chart_and_prelude_junk_are_rejected():
    module = native_engine._module
    chart_json = json.dumps([
        {"type": "BPM", "bpm": 120, "beat": 0},
        {"type": "Single", "lane": 0, "beat": 8.0},
        {"type": "Single", "lane": 4, "beat": 8.0},
        {"type": "Single", "lane": 6, "beat": 9.0},
    ])
    timeline = module.ChartTimeline.from_json(chart_json)
    sync = module.SongClockSynchronizer(timeline, {})
    sync.set_anchor(5.30, 0.5)
    # 错误的谱面：hold 观测与 tap 判定语义不兼容。
    sync.observe(0, "hold", 9.30)
    sync.observe(4, "hold", 9.44)
    sync.observe(6, "tap", 10.31)
    state = sync.state()
    assert state["status"] != "locked"
    # GO/前奏静态误检：过早的证据落在保护窗内。
    sync2 = module.SongClockSynchronizer(timeline, {})
    sync2.set_anchor(5.30, 0.5)
    sync2.observe(0, "tap", 0.5)
    sync2.observe(4, "tap", 0.7)
    sync2.observe(6, "tap", 0.9)
    assert sync2.state()["status"] == "pending"


@pytest.mark.skipif(not TRACE_64.exists(), reason="失败证据不在本机")
def test_cooperative_64_trace_locks_before_first_hp_loss():
    if not native_engine.available():
        pytest.skip("native 未构建")
    observations = sync_front.extract_observations(TRACE_64, until_s=25.0)
    hp_loss_ms = sync_front.first_hp_loss_ms(TRACE_64)
    timeline = native_engine.compile_chart(CHART_64)
    anchor = sync_front.derive_go_anchor(observations, timeline.start_time_s)
    assert anchor is not None
    sync = native_engine.NativeRealtimeEngine(timeline).synchronizer(
        sync_config={"min_samples_with_anchor": 4},
    )
    sync.set_anchor(*anchor)
    locked_at: float | None = None
    for observation in observations:
        if hp_loss_ms and observation.time_s * 1000 > hp_loss_ms:
            break
        sync.observe(observation.lane, observation.kind, observation.time_s)
        if sync.state()["status"] == "locked":
            locked_at = observation.time_s
            break
    state = sync.state()
    assert state["status"] == "locked"
    assert state["samples"] >= 4
    assert state["lanes"] >= 2
    assert abs(state["offset_s"] - (-anchor[0])) <= anchor[1] + 0.15
    assert locked_at is not None and hp_loss_ms is not None
    assert locked_at * 1000 < hp_loss_ms


@pytest.mark.skipif(not TRACE_165.exists(), reason="失败证据不在本机")
def test_cooperative_165_trace_locks_before_first_hp_loss():
    if not native_engine.available():
        pytest.skip("native 未构建")
    observations = sync_front.extract_observations(TRACE_165, until_s=25.0)
    hp_loss_ms = sync_front.first_hp_loss_ms(TRACE_165)
    timeline = native_engine.compile_chart(CHART_165)
    anchor = sync_front.derive_go_anchor(observations, timeline.start_time_s)
    assert anchor is not None
    sync = native_engine.NativeRealtimeEngine(timeline).synchronizer(
        sync_config={"min_samples_with_anchor": 2, "max_mad_s": 0.10},
    )
    sync.set_anchor(*anchor)
    locked_at: float | None = None
    for observation in observations:
        if hp_loss_ms and observation.time_s * 1000 > hp_loss_ms:
            break
        sync.observe(observation.lane, observation.kind, observation.time_s)
        if sync.state()["status"] == "locked":
            locked_at = observation.time_s
            break
    state = sync.state()
    assert state["status"] == "locked"
    assert state["samples"] == 2
    assert state["lanes"] == 2
    assert abs(state["offset_s"] - (-anchor[0])) <= anchor[1] + 0.15
    assert locked_at is not None and hp_loss_ms is not None
    assert locked_at * 1000 < hp_loss_ms


@pytest.mark.skipif(not TRACE_64.exists(), reason="失败证据不在本机")
@pytest.mark.parametrize(
    ("trace_path", "chart_path"),
    [(TRACE_64, CHART_165), (TRACE_165, CHART_64)],
)
def test_failed_traces_reject_wrong_chart(trace_path: Path, chart_path: Path):
    if not native_engine.available():
        pytest.skip("native 未构建")
    if not trace_path.exists():
        pytest.skip("失败证据不在本机")
    observations = sync_front.extract_observations(trace_path, until_s=25.0)
    hp_loss_ms = sync_front.first_hp_loss_ms(trace_path)
    timeline = native_engine.compile_chart(chart_path)
    anchor = sync_front.derive_go_anchor(observations, timeline.start_time_s)
    sync = native_engine.NativeRealtimeEngine(timeline).synchronizer(
        sync_config={"min_samples_with_anchor": 2, "max_mad_s": 0.10},
    )
    if anchor is not None:
        sync.set_anchor(*anchor)
    for observation in observations:
        if hp_loss_ms and observation.time_s * 1000 > hp_loss_ms:
            break
        sync.observe(observation.lane, observation.kind, observation.time_s)
        if sync.state()["status"] == "locked":
            break
    assert sync.state()["status"] != "locked"


@pytest.mark.skipif(not TRACE_64.exists(), reason="失败证据不在本机")
def test_static_go_prelude_junk_produces_no_observations():
    # 开场 0~5 秒只有 GO/前奏静态残影，运动门禁必须全部排除。
    observations = sync_front.extract_observations(TRACE_64, until_s=5.0)
    assert observations == []


@pytest.mark.parametrize('broken_marker',[False,True])
def test_opening_observes_native_gate_without_changing_capture_cadence(monkeypatch,broken_marker):
    import sys
    original=RealtimeEngine
    phases=[];markers=[]
    class Recorder:
        opening_seconds=20
        supports_frame_metadata=True
        def record_phase(self,image,timestamp,phase,**kwargs):phases.append((timestamp,phase,kwargs.get('frame_metadata')))
        def mark_first_note(self,stamp):
            markers.append(stamp)
            if broken_marker:raise OSError('optional marker failed')
        def record(self,*a,**kw):pass
        def close(self):pass
    def build(*a,**kw):
        kw['debug_recorder']=Recorder()
        return original(*a,**kw)
    monkeypatch.setattr(sys.modules[__name__],'RealtimeEngine',build)
    test_engine_waits_for_photogate_then_switches_to_5hz_monitor(monkeypatch)
    gate=[entry for entry in phases if entry[1]=='native-first-note-gate']
    assert len(gate)==3 and all('observed_s' in entry[2] for entry in gate)
    assert len(markers)==1


def test_prearm_optional_observer_and_broken_stdout_still_reach_ready(monkeypatch):
    backend = object.__new__(NativeMinitouchBackend)
    backend._state = "arming"
    backend._device_error = None
    backend._device = SimpleNamespace(connected=True)
    backend._require_probe = False
    joins, observations = [], []
    class DeviceThread:
        def is_alive(self):
            return len(joins) < 2
        def join(self, timeout):
            joins.append(timeout)
    backend._device_thread = DeviceThread()
    def observe():
        observations.append(True)
        raise OSError("optional screenshot unavailable")
    def broken_print(*args, **kwargs):
        raise BrokenPipeError("stdout unavailable")
    monkeypatch.setattr("builtins.print", broken_print)
    assert backend.wait_until_ready(2, wait_observer=observe, should_stop=lambda: False)
    assert observations == [True]
    assert backend._state == "armed"


def test_native_device_without_handshake_cannot_confirm_release(monkeypatch):
    device = NativeMinitouchDevice("adb", "serial")
    monkeypatch.setattr(device, "_run_adb_cleanup", lambda *args, timeout_s: True)
    assert device.stop_with_deadline(0.05) is False
    assert device.release_diagnostics["release_sequence_confirmed"] is False
    assert device.release_diagnostics["release_sequence_error"] == "invalid-contact-handshake"
