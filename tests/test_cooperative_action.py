from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import agent.realtime.cooperative_action as cooperative_action
from agent.realtime.cooperative_action import (
    COOPERATIVE_DIFFICULTY_TARGETS,
    DISCONNECT_CONFIRM_INTERRUPT_POINT,
    DISCONNECT_CONTINUE_INTERRUPT_POINT,
    MEMBER_DOWNLOAD_TIMEOUT_SECONDS,
    CooperativeLiveFinalize,
    CooperativeLiveAction,
    CooperativeLiveFlow,
    CooperativePlayfieldEntryEvidence,
    JumpOutUnavailable,
    MemberExited,
    RoomPreparationTimeout,
    classify_room_tier,
    configure_cooperative_settings,
    cooperative_play_params,
    cooperative_profile_preflight,
    current_cooperative_settings,
    DEFAULT_SETTINGS,
    should_stay_in_room,
)
from agent.realtime.final_cover import FinalCoverIdentityConflict
from agent.realtime.life_monitor import LifeReading
from agent.realtime.live_session import reset_live_run, update_live_run


ROOT = Path(__file__).parents[1]


def _bare_flow():
    flow = object.__new__(CooperativeLiveFlow)
    flow.context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    # 绕过构造器的流程测试仍须提供正常任务已冻结的保护开关。
    flow.settings = {"cooperative_member_loading_guard_enabled": True}
    flow.verify_preplay_recovery = lambda: None
    return flow


@pytest.mark.parametrize("trial,expected_timeout,expected_clicks", [(False, 30, []), (True, 45, [12, 24])])
def test_room_entry_reclick_has_bounded_selection_evidence(monkeypatch, trial, expected_timeout, expected_clicks):
    clock = [0.0]
    flow = _bare_flow()
    flow.room_recovery_trial = trial
    flow.capture = lambda: "selection"
    flow.visible = lambda _image, name, *args: name == "room_search"
    clicks = []
    flow.click = lambda point: clicks.append((clock[0], point))
    monkeypatch.setattr(cooperative_action.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(cooperative_action.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    with pytest.raises(RuntimeError, match="entry timeout"):
        flow.verify_room_entry("entry timeout", confirm_point=cooperative_action.ROOM_CONFIRM_POINT)
    assert clock[0] == expected_timeout
    assert clicks == [(second, cooperative_action.ROOM_CONFIRM_POINT) for second in expected_clicks]


def test_room_entry_never_reclicks_after_selection_departure(monkeypatch):
    clock = [0.0]
    flow = _bare_flow()
    flow.room_recovery_trial = True
    flow.capture = lambda: "selection" if clock[0] < 11.75 else "loading"
    flow.visible = lambda image, name, *args: image == "selection" and name == "room_search"
    flow.click = lambda _point: pytest.fail("离开选择页后不能重按")
    monkeypatch.setattr(cooperative_action.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(cooperative_action.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    flow.verify_room_entry("timeout", confirm_point=cooperative_action.ROOM_CONFIRM_POINT)
    assert clock[0] == 12.25


def test_room_preparation_trial_raises_after_180_seconds_without_jump(monkeypatch):
    clock = [0.0]
    flow = _bare_flow()
    flow.room_recovery_trial = True
    flow.wait_for = lambda names, timeout: (clock.__setitem__(0, clock[0] + timeout) or (None, None))
    flow.jump_after_startup_failure = lambda _reason: pytest.fail("候选超时必须走主页恢复")
    monkeypatch.setattr(cooperative_action.time, "monotonic", lambda: clock[0])
    with pytest.raises(RoomPreparationTimeout, match="180秒"):
        flow.wait_for_preparation()
    assert clock[0] == 180


@pytest.mark.parametrize("stop_at", [1, 3, 5])
def test_room_timeout_budget_checks_stop_before_failure(monkeypatch, stop_at):
    flow = _bare_flow()
    flow.room_recovery_trial = True
    flow.settings.update(count=1)
    attempts, recoveries, failures = [], [], []
    def attempt(reuse_room=False):
        attempts.append(reuse_room)
        flow.context.tasker.stopping = len(attempts) == stop_at
        raise RoomPreparationTimeout("preparation timeout")
    flow.run_attempt = attempt
    flow.recover_room_preparation_timeout = recoveries.append
    monkeypatch.setattr(cooperative_action, "record_failure_reason", failures.append)
    assert flow.run() is True
    assert len(attempts) == stop_at
    assert len(recoveries) == stop_at - 1
    assert failures == []


def test_completed_round_resets_room_and_member_exit_budgets(monkeypatch):
    flow = _bare_flow()
    flow.room_recovery_trial = True
    flow.settings.update(count=2, entry_method="normal", member_exit_policy="reconnect", max_reconnects=1)
    outcomes = iter([MemberExited("left"), RoomPreparationTimeout("wait"), RoomPreparationTimeout("wait"), True,
                     MemberExited("left"), RoomPreparationTimeout("wait"), RoomPreparationTimeout("wait"), True])
    flags, progress, reconnects = [], [], []
    def attempt(reuse_room=False):
        flags.append(reuse_room)
        result = next(outcomes)
        if isinstance(result, Exception):
            raise result
        return result
    def handle(count):
        reconnects.append(count)
        assert count == 0
        return count + 1
    flow.run_attempt = attempt
    flow.handle_member_exit = handle
    flow.recover_room_preparation_timeout = lambda _reason: None
    flow.return_to_room_selection = lambda: None
    flow.progress_callback = lambda done, total: progress.append((done, total))
    assert flow.run() is True
    assert flags == [False] * 8
    assert progress == [(1, 2), (2, 2)]
    assert reconnects == [0, 0]


@pytest.mark.parametrize("recovered,stop", [(True, False), (False, False), (True, True), (False, True)])
def test_room_timeout_recovery_requires_home_then_selection(monkeypatch, recovered, stop):
    flow = _bare_flow()
    frames = iter(["home", "live", "selection"])
    calls, clicks = [], []
    def recover(_self, context, argv):
        params = json.loads(argv.custom_action_param)
        calls.append(params)
        assert context is flow.context
        context.tasker.stopping = stop
        return recovered
    monkeypatch.setattr(cooperative_action.CommonRecover, "run", recover)
    monkeypatch.setattr(cooperative_action, "discard_prearmed_backend", lambda _reason: None)
    monkeypatch.setattr(cooperative_action.time, "sleep", lambda _seconds: None)
    flow.capture = lambda: next(frames)
    flow.click = clicks.append
    flow.visible = lambda image, name, *args: (image == "live" and name == "live_entry") or (image == "selection" and name == "room_search")
    flow.pipeline_box = lambda image, node: object() if image == "home" and node == "CooperativeHomeMarker" else None
    flow.template_box = lambda image, name, *args: (975, 448, 170, 78) if image == "live" else None
    if stop:
        with pytest.raises(InterruptedError):
            flow.recover_room_preparation_timeout("wait")
    elif not recovered:
        with pytest.raises(RuntimeError, match="无法恢复主页"):
            flow.recover_room_preparation_timeout("wait")
    else:
        flow.recover_room_preparation_timeout("wait")
    assert calls[0]["restart_limit"] == 1
    assert calls[0]["escape_timeout_ms"] == 60000
    assert calls[0]["home_node"] == "CooperativeHomeMarker"
    assert clicks == ([(1175, 645), (1060, 487)] if recovered and not stop else [])


def test_room_timeout_recovery_failure_does_not_start_new_attempt():
    flow = _bare_flow()
    flow.room_recovery_trial = True
    attempts = []
    def attempt(reuse_room=False):
        attempts.append(True)
        raise RoomPreparationTimeout("wait")
    flow.run_attempt = attempt
    flow.recover_room_preparation_timeout = lambda _reason: (_ for _ in ()).throw(RuntimeError("recovery failed"))
    with pytest.raises(RuntimeError, match="recovery failed"):
        flow.run()
    assert attempts == [True]


@pytest.mark.parametrize("count", [0, 1, 100, 999])
def test_cooperative_accepts_infinite_and_new_count_limit(count):
    assert configure_cooperative_settings({"reset": True, "count": count})["count"] == count


def test_cooperative_unlimited_continues_until_stop_without_final_round():
    flow = _bare_flow()
    flow.settings = {"count": 0, "entry_method": "normal"}
    completed = []
    navigation = []
    flow.run_attempt = lambda **_kwargs: True
    flow.return_to_room_selection = lambda: navigation.append(True)

    def progress(current, total):
        assert total == 0
        completed.append(current)
        if current == 5:
            flow.context.tasker.stopping = True

    flow.progress_callback = progress
    assert flow.run() is True
    assert completed == [1, 2, 3, 4, 5]
    assert len(navigation) == 4


def test_cooperative_retry_budget_is_not_clamped_to_three():
    flow = _bare_flow()
    flow.settings = {"count": 1, "play_failure_retry_count": 99, "entry_method": "normal"}
    attempts = []
    flow.recover_after_play_failure = lambda _reason: None

    def attempt(**_kwargs):
        attempts.append(True)
        return len(attempts) == 100

    flow.run_attempt = attempt
    assert flow.run() is True
    assert len(attempts) == 100


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def room_frame(hue: int) -> np.ndarray:
    hsv = np.zeros((720, 1280, 3), dtype=np.uint8)
    hsv[194:487, 525:753] = (hue, 220, 220)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def _fake_jump_flow(
    monkeypatch,
    *,
    templates,
    visible_results,
    gate_block,
    block_results=None,
):
    """构造只含历史跳车实现所需成员的 CooperativeLiveFlow 与假控制器。"""
    class Job:
        def __init__(self, value):
            self._value = value

        def wait(self):
            return self

        def get(self):
            return self._value

    class Controller:
        def __init__(self):
            self.shell_calls = []
            self.keys = []
            self.started = []

        def post_shell(self, command, timeout=20000):
            self.shell_calls.append(command)
            return Job("")

        def post_click_key(self, key):
            self.keys.append(key)
            return Job(None)

        def post_start_app(self, package):
            self.started.append(package)
            return Job(None)

    controller = Controller()
    flow = _bare_flow()
    flow.context = SimpleNamespace(
        tasker=SimpleNamespace(stopping=False, controller=controller)
    )
    flow.templates = dict(templates)
    clicks: list[tuple[int, int]] = []
    dismiss_calls: list[bool] = []
    flow.capture = lambda: np.zeros((720, 1280, 3), dtype=np.uint8)
    flow.visible = (
        lambda image, name, threshold=0.9: visible_results.get(name, False)
    )
    flow.click = clicks.append
    flow.dismiss_connect_failed = lambda: dismiss_calls.append(True)

    pending_blocks = list(block_results) if block_results is not None else None

    class Gate:
        def __init__(self, shell):
            self.shell = shell
            self.restored = 0
            self.last_error = None
            self.block_result = (
                pending_blocks.pop(0) if pending_blocks else gate_block
            )

        def block(self):
            return self.block_result

        def cleanup_stale(self):
            return True

        def restore(self):
            self.restored += 1
            return True

    gates = []

    def gate_factory(shell):
        gate = Gate(shell)
        gates.append(gate)
        return gate

    # uidrange 失败后会回退 iptables，两套后端都必须走同一个假门禁。
    monkeypatch.setattr(
        cooperative_action, "UidBlackholeGate", gate_factory
    )
    monkeypatch.setattr(
        cooperative_action, "GameNetworkGate", gate_factory
    )
    return flow, controller, clicks, dismiss_calls, gates


def test_room_tier_classifier_covers_all_four_carousel_cards():
    assert classify_room_tier(room_frame(90)) == "free"
    assert classify_room_tier(room_frame(174)) == "beginner"
    assert classify_room_tier(room_frame(103)) == "chief"
    assert classify_room_tier(room_frame(19)) == "legend"
    assert classify_room_tier(room_frame(55)) is None


def test_disconnect_jump_out_switches_dismisses_and_restores(monkeypatch):
    flow, controller, clicks, dismiss_calls, gates = _fake_jump_flow(
        monkeypatch,
        templates={
            "disconnect_continue_body": np.zeros((10, 10, 3), dtype=np.uint8),
            "disconnect_confirm_body": np.zeros((10, 10, 3), dtype=np.uint8),
        },
        visible_results={
            "disconnect_continue_body": True,
            "disconnect_confirm_body": True,
        },
        gate_block=True,
    )
    assert flow.disconnect_jump_out() is True
    assert controller.keys == [3]
    assert controller.started == [cooperative_action.GAME_PACKAGE]
    assert clicks == [
        DISCONNECT_CONTINUE_INTERRUPT_POINT,
        DISCONNECT_CONFIRM_INTERRUPT_POINT,
    ]
    assert dismiss_calls == [True]
    assert gates[0].restored == 2


def test_disconnect_jump_out_missing_template_fails_before_any_device_action(
    monkeypatch,
):
    flow, controller, clicks, dismiss_calls, gates = _fake_jump_flow(
        monkeypatch,
        templates={},
        visible_results={},
        gate_block=True,
    )
    assert flow.disconnect_jump_out() is False
    assert controller.keys == []
    assert controller.started == []
    assert clicks == []
    assert dismiss_calls == []
    assert gates[0].restored == 1


def test_disconnect_jump_out_restores_network_when_gate_block_fails(
    monkeypatch,
):
    flow, controller, clicks, dismiss_calls, gates = _fake_jump_flow(
        monkeypatch,
        templates={
            "disconnect_continue_body": np.zeros((10, 10, 3), dtype=np.uint8),
            "disconnect_confirm_body": np.zeros((10, 10, 3), dtype=np.uint8),
        },
        visible_results={},
        gate_block=False,
    )
    assert flow.disconnect_jump_out() is False
    assert controller.keys == []
    # uidrange 在回退前被显式 restore；iptables 回退失败后由 finally 兜底。
    assert gates[0].restored == 1
    assert gates[1].restored == 1


def test_disconnect_jump_out_falls_back_to_iptables_owner(monkeypatch):
    """MuMu 12 之外的旧内核不支持 uidrange 时仍能按 iptables 跳车。"""
    flow, controller, clicks, dismiss_calls, gates = _fake_jump_flow(
        monkeypatch,
        templates={
            "disconnect_continue_body": np.zeros((10, 10, 3), dtype=np.uint8),
            "disconnect_confirm_body": np.zeros((10, 10, 3), dtype=np.uint8),
        },
        visible_results={
            "disconnect_continue_body": True,
            "disconnect_confirm_body": True,
        },
        gate_block=False,
        block_results=[False, True],
    )
    assert flow.disconnect_jump_out() is True
    assert len(gates) == 2
    assert gates[0].restored == 1
    assert gates[1].restored == 2
    assert controller.keys == [3]
    assert dismiss_calls == [True]


def test_disconnect_jump_out_restores_network_when_popup_times_out(
    monkeypatch,
):
    flow, controller, clicks, dismiss_calls, gates = _fake_jump_flow(
        monkeypatch,
        templates={
            "disconnect_continue_body": np.zeros((10, 10, 3), dtype=np.uint8),
            "disconnect_confirm_body": np.zeros((10, 10, 3), dtype=np.uint8),
        },
        visible_results={},
        gate_block=True,
    )
    assert flow.disconnect_jump_out(popup_timeout_s=0.2) is False
    assert controller.keys == [3]
    assert controller.started == [cooperative_action.GAME_PACKAGE]
    assert clicks == []
    assert dismiss_calls == []
    assert gates[0].restored == 1


class _FakeJob:
    def wait(self):
        return self


def _make_play_flow(monkeypatch, *, jump_requested):
    class Play:
        def run_for_flow(self, context, params):
            return False

    monkeypatch.setattr(cooperative_action, "RealtimeProfilePlay", Play)
    monkeypatch.setattr(
        cooperative_action,
        "current_live_run",
        lambda: SimpleNamespace(disconnect_jump_requested=jump_requested),
    )
    flow = _bare_flow()
    flow.settings = dict(DEFAULT_SETTINGS)
    flow.action_argv = lambda params: params
    keys = []
    started = []

    class Controller:
        def post_click_key(self, key):
            keys.append(key)
            return _FakeJob()

        def post_start_app(self, package):
            started.append(package)
            return _FakeJob()

    flow.context = SimpleNamespace(
        tasker=SimpleNamespace(stopping=False, controller=Controller())
    )
    return flow, keys, started


def test_play_ends_task_when_live_run_requests_jump(monkeypatch):
    flow, keys, started = _make_play_flow(monkeypatch, jump_requested=True)

    with pytest.raises(JumpOutUnavailable):
        flow.play()
    # 生命归零：先回主页（HOME）再切回游戏，然后直接结束任务。
    assert keys == [3]
    assert started == [cooperative_action.GAME_PACKAGE]


def test_play_skips_jump_without_live_run_signal(monkeypatch):
    flow, _, _ = _make_play_flow(monkeypatch, jump_requested=False)

    assert flow.play() is False


def test_startup_failure_jump_homes_reopens_and_records_reason(monkeypatch):
    flow, keys, started = _make_play_flow(monkeypatch, jump_requested=False)
    failures = []
    monkeypatch.setattr(cooperative_action, "require_game_foreground", lambda _c: None)
    monkeypatch.setattr(
        cooperative_action,
        "foreground_package",
        lambda _c: cooperative_action.GAME_PACKAGE,
    )
    monkeypatch.setattr(cooperative_action, "record_failure_reason", failures.append)
    monkeypatch.setattr(cooperative_action.time, "sleep", lambda _seconds: None)

    with pytest.raises(JumpOutUnavailable, match="startup failed"):
        flow.jump_after_startup_failure("startup failed")

    assert keys == [3]
    assert started == [cooperative_action.GAME_PACKAGE]
    assert failures == ["startup failed；请手动跳车"]


def test_run_attempt_propagates_startup_jump_without_failure_capture():
    flow = _bare_flow()
    flow.enter_room = lambda: None
    flow.wait_for_preparation = lambda: None
    flow.prepare = lambda: (_ for _ in ()).throw(
        JumpOutUnavailable("startup failed")
    )
    flow.capture = lambda: (_ for _ in ()).throw(
        AssertionError("不应在跳车后再次截图")
    )

    with pytest.raises(JumpOutUnavailable, match="startup failed"):
        flow.run_attempt()


def _fake_member_exit_watch_flow(frame, timeout):
    flow = _bare_flow()
    flow.context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    dismissed = []
    flow.capture = lambda: frame.copy()
    flow.visible = (
        lambda image, name, threshold=0.9: name == "member_exit_title"
    )
    flow.playfield_entry_evidence = SimpleNamespace(reset=lambda: None)
    flow.dismiss_member_exit = lambda: dismissed.append(True)
    flow.watch_member_exit_before_black(timeout=timeout)
    return dismissed


def test_member_exit_watch_dismisses_popup_before_black():
    frame = np.full((720, 1280, 3), 255, dtype=np.uint8)
    flow = _bare_flow()
    flow.context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    dismissed = []
    flow.capture = lambda: frame.copy()
    flow.visible = (
        lambda image, name, threshold=0.9: name == "member_exit_title"
    )
    flow.playfield_entry_evidence = SimpleNamespace(reset=lambda: None)
    flow.dismiss_member_exit = lambda: dismissed.append(True)
    with pytest.raises(MemberExited):
        flow.watch_member_exit_before_black(timeout=2.0)
    assert dismissed == [True]


def test_member_exit_watch_returns_immediately_on_black_transition():
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    dismissed = _fake_member_exit_watch_flow(frame, timeout=2.0)
    assert dismissed == []


def test_member_exit_watch_motion_without_identity_waits_to_timeout(monkeypatch, capsys):
    frame = np.full((720, 1280, 3), 128, dtype=np.uint8)
    flow = _bare_flow()
    flow._preparation_gates_complete = True
    flow.context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    flow.capture = lambda: frame.copy()
    flow.visible = lambda image, name, threshold=0.9: False
    flow.playfield_detector = lambda image: True
    flow.playfield_entry_evidence = SimpleNamespace(
        reset=lambda: None,
        observe=lambda image, *, playfield_visible: True,
    )
    monitored = []

    def monitor(image):
        monitored.append(image)
        raise JumpOutUnavailable("missed transition")

    flow.wait_for_life_depleted_after_missed_transition = monitor
    flow.make_final_cover_entry_resolver = lambda: None
    flow.jump_after_download_timeout = lambda: (_ for _ in ()).throw(
        JumpOutUnavailable("startup timeout")
    )
    clock = [0.0]
    monkeypatch.setattr(cooperative_action.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(cooperative_action.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    with pytest.raises(JumpOutUnavailable, match="startup timeout"):
        flow.watch_member_exit_before_black(timeout=2.0)
    assert "outcome=timeout" in capsys.readouterr().out
    assert not monitored


def test_member_exit_watch_default_covers_slow_ready_countdown(monkeypatch):
    waiting = np.full((720, 1280, 3), 128, dtype=np.uint8)
    black = np.zeros((720, 1280, 3), dtype=np.uint8)
    clock = [0.0]
    flow = _bare_flow()
    flow.context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    flow.capture = lambda: (black if clock[0] >= 20.0 else waiting).copy()
    flow.visible = lambda image, name, threshold=0.9: False
    flow.playfield_detector = lambda image: False
    flow.playfield_entry_evidence = SimpleNamespace(
        reset=lambda: None,
        observe=lambda image, *, playfield_visible: False,
    )
    monkeypatch.setattr(cooperative_action.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        cooperative_action.time,
        "sleep",
        lambda seconds: clock.__setitem__(0, clock[0] + seconds),
    )

    assert flow.watch_member_exit_before_black() == "black"
    assert 20.0 <= clock[0] < MEMBER_DOWNLOAD_TIMEOUT_SECONDS


def test_member_exit_watch_accepts_matching_final_cover_without_black(monkeypatch):
    cover = np.full((720, 1280, 3), 128, dtype=np.uint8)
    resolution = SimpleNamespace(confirmation=SimpleNamespace(song_id="confirmed"))
    observations = [None, resolution]
    changes = []
    clock = [0.0]
    flow = _bare_flow()
    flow._preparation_gates_complete = True
    reset_live_run(mode="cooperative", difficulty="Expert", prepared_for_play=True)
    flow.context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    flow.capture = lambda: cover.copy()
    flow.visible = lambda image, name, threshold=0.9: False
    flow.playfield_detector = lambda image: False
    flow.playfield_entry_evidence = SimpleNamespace(
        reset=lambda: None,
        observe=lambda image, *, playfield_visible: False,
    )
    flow.make_final_cover_entry_resolver = lambda: SimpleNamespace(
        observe=lambda image: observations.pop(0),
    )
    monkeypatch.setattr(
        cooperative_action,
        "update_live_run",
        lambda **kw: changes.append(kw),
    )
    monkeypatch.setattr(cooperative_action.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        cooperative_action.time,
        "sleep",
        lambda seconds: clock.__setitem__(0, clock[0] + seconds),
    )

    assert flow.watch_member_exit_before_black(timeout=2.0) == "final-cover"
    assert len(changes) == 1
    assert changes[0]["startup_final_cover_resolution"] is resolution
    assert np.array_equal(changes[0]["startup_final_cover_image"], cover)


def test_member_loading_motion_cannot_preempt_final_cover(monkeypatch):
    from agent.realtime import final_cover

    loading = np.full((720, 1280, 3), 80, dtype=np.uint8)
    icon = final_cover.member_loading_icon()
    loading[600:600 + icon.shape[0], 20:20 + icon.shape[1]] = icon
    moving = loading.copy()
    moving[500:540, 600:640] = 255
    moving_again = loading.copy()
    moving_again[500:540, 640:680] = 255
    blank = np.full_like(loading, 80)
    black = np.zeros_like(loading)
    images = iter([loading, moving, moving_again, blank, blank, black])
    flow = _bare_flow()
    flow.capture = lambda: next(images)
    flow.visible = lambda *_args: False
    flow.playfield_detector = lambda _image: True
    flow.playfield_entry_evidence = CooperativePlayfieldEntryEvidence()
    flow.make_final_cover_entry_resolver = lambda: final_cover.FinalCoverResolver(
        difficulty="Expert", observed_level=28, observed_title="SAVIOR OF SONG",
        repository=SimpleNamespace(resolve=lambda *_a, **_k: None),
        reject_member_loading=True,
    )
    flow.wait_for_life_depleted_after_missed_transition = lambda _image: (
        _ for _ in ()
    ).throw(AssertionError("加载页动态不能抢占最终封面检测"))
    monkeypatch.setattr(cooperative_action.time, "sleep", lambda _seconds: None)
    assert flow.watch_member_exit_before_black(timeout=2) == "black"


def test_startup_diagnostics_cover_first_ready_click_and_attempt_cleanup(tmp_path, monkeypatch):
    frame = np.full((720, 1280, 3), 128, dtype=np.uint8)
    flow = _bare_flow()
    flow.settings["diagnostic_trace"] = True
    flow.enter_room = lambda: None
    flow.wait_for_preparation = lambda: None
    flow.capture = lambda: np.zeros_like(frame)
    flow.visible = lambda *_args: False
    buttons = iter([(100, 100, 50, 50), None])
    flow.template_box = lambda *_args: next(buttons)
    clicks = []
    flow.click = lambda point: clicks.append(point)
    flow.prepare = lambda: flow.ready_up_and_verify(initial_image=frame)
    flow.play = lambda: True
    monkeypatch.setattr(cooperative_action, "PROJECT_ROOT", tmp_path)
    reset_live_run(mode="cooperative", difficulty="Expert")
    assert flow.run_attempt() is True
    assert clicks == [(125, 125)]
    output = next((tmp_path / "debug" / "recordings").iterdir())
    rows = [json.loads(line) for line in (output / "observations.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["phase"] for row in rows] == ["ready-before-click", "ready-delivery"]
    assert rows[0]["cached_preparation"] is True
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["startup_policy"] == "final-cover-first"
    assert summary["loading_guard_enabled"] is True
    assert flow._startup_recorder is None


def test_missed_transition_monitor_jumps_after_confirmed_zero(monkeypatch):
    frame = np.full((720, 1280, 3), 128, dtype=np.uint8)
    readings = iter(
        [
            LifeReading(True, 1000),
            LifeReading(True, 1000),
            LifeReading(True, 1000),
            LifeReading(True, 0),
            LifeReading(True, 0),
            LifeReading(True, 0),
        ]
    )
    clock = [0.0]
    flow = _bare_flow()
    flow.context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    flow.detector = SimpleNamespace(detect=lambda image: next(readings))
    flow.capture = lambda: frame.copy()
    reasons = []

    def jump(reason):
        reasons.append(reason)
        raise JumpOutUnavailable(reason)

    flow.jump_after_startup_failure = jump
    monkeypatch.setattr(cooperative_action.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        cooperative_action.time,
        "sleep",
        lambda seconds: clock.__setitem__(0, clock[0] + seconds),
    )

    with pytest.raises(JumpOutUnavailable, match="生命归零"):
        flow.wait_for_life_depleted_after_missed_transition(frame, timeout=2.0)
    assert len(reasons) == 1


def test_member_exit_watch_does_not_accept_static_prepare_page_as_playfield(
    monkeypatch,
):
    frame = np.full((720, 1280, 3), 128, dtype=np.uint8)
    flow = _bare_flow()
    flow._preparation_gates_complete = True
    flow.context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    flow.capture = lambda: frame.copy()
    flow.visible = lambda image, name, threshold=0.9: False
    flow.playfield_detector = lambda image: True
    flow.playfield_entry_evidence = SimpleNamespace(
        reset=lambda: None,
        observe=lambda image, *, playfield_visible: False,
    )
    jumped = []

    def jump():
        jumped.append(True)
        raise JumpOutUnavailable("startup timeout")

    flow.jump_after_download_timeout = jump
    clock = [0.0]
    monkeypatch.setattr(cooperative_action.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        cooperative_action.time,
        "sleep",
        lambda seconds: clock.__setitem__(0, clock[0] + seconds),
    )

    with pytest.raises(JumpOutUnavailable, match="startup timeout"):
        flow.watch_member_exit_before_black(timeout=0.1)
    assert jumped == [True]


def test_cooperative_playfield_entry_evidence_requires_narrow_motion():
    evidence = CooperativePlayfieldEntryEvidence()
    static = np.full((720, 1280, 3), 80, dtype=np.uint8)
    narrow_motion = static.copy()
    narrow_motion[500:540, 600:640] = 255
    narrow_motion_followup = static.copy()
    narrow_motion_followup[500:540, 640:680] = 255
    broad_transition = static.copy()
    broad_transition[430:570, :, :] = 180

    assert evidence.observe(static, playfield_visible=True) is False
    assert evidence.observe(static, playfield_visible=True) is False
    assert evidence.observe(broad_transition, playfield_visible=True) is False
    assert evidence.observe(static, playfield_visible=True) is False
    assert evidence.observe(narrow_motion, playfield_visible=True) is False
    assert evidence.observe(narrow_motion_followup, playfield_visible=True) is True


def test_member_exit_watch_resets_motion_evidence_between_rounds(monkeypatch):
    static = np.full((720, 1280, 3), 80, dtype=np.uint8)
    narrow = static.copy()
    narrow[500:540, 600:640] = 255
    black = np.zeros((720, 1280, 3), dtype=np.uint8)
    frames = iter([static, narrow, black, static, narrow])
    flow = _bare_flow()
    flow._preparation_gates_complete = True
    flow.context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    flow.capture = lambda: next(frames).copy()
    flow.visible = lambda image, name, threshold=0.9: False
    flow.playfield_detector = lambda image: True
    flow.playfield_entry_evidence = CooperativePlayfieldEntryEvidence()
    flow.jump_after_download_timeout = lambda: (_ for _ in ()).throw(
        JumpOutUnavailable("startup timeout")
    )
    clock = [0.0]
    monkeypatch.setattr(cooperative_action.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        cooperative_action.time,
        "sleep",
        lambda seconds: clock.__setitem__(0, clock[0] + seconds),
    )

    assert flow.watch_member_exit_before_black(timeout=1.0) == "black"
    with pytest.raises(JumpOutUnavailable, match="startup timeout"):
        flow.watch_member_exit_before_black(timeout=0.2)


def test_ready_up_observes_black_during_post_click_delivery_window():
    ready = np.full((720, 1280, 3), 128, dtype=np.uint8)
    black = np.zeros((720, 1280, 3), dtype=np.uint8)
    frames = iter([ready, black])
    flow = _bare_flow()
    flow.context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    flow.capture = lambda: next(frames).copy()
    flow.template_box = lambda image, name, threshold: (100, 200, 80, 40)
    flow.visible = lambda image, name, threshold=0.9: False
    clicks = []
    flow.click = clicks.append

    assert flow.ready_up_and_verify() == "black"
    assert clicks == [(140, 220)]


def test_ready_up_reuses_verified_preparation_image_without_refresh():
    cached = np.full((720, 1280, 3), 128, dtype=np.uint8)
    flow = _bare_flow()
    flow.context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    flow.capture = lambda: (_ for _ in ()).throw(
        AssertionError("可信准备页帧包含按钮时不应重复刷新")
    )
    flow.template_box = lambda image, name, threshold: (
        (100, 200, 80, 40) if name == "ready_button" and image is cached else None
    )
    flow.watch_ready_delivery_after_click = lambda: "button-gone"
    clicks = []
    flow.click = clicks.append

    assert flow.ready_up_and_verify(initial_image=cached) == "button-gone"
    assert clicks == [(140, 220)]


def test_ready_up_refreshes_when_cached_image_does_not_contain_button():
    cached = np.zeros((720, 1280, 3), dtype=np.uint8)
    fresh = np.full((720, 1280, 3), 128, dtype=np.uint8)
    captures = []
    flow = _bare_flow()
    flow.context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    flow.capture = lambda: (captures.append(True), fresh)[1]
    flow.template_box = lambda image, name, threshold: (
        (100, 200, 80, 40) if name == "ready_button" and image is fresh else None
    )
    flow.watch_ready_delivery_after_click = lambda: "button-gone"
    clicks = []
    flow.click = clicks.append

    assert flow.ready_up_and_verify(initial_image=cached) == "button-gone"
    assert len(captures) == 1
    assert clicks == [(140, 220)]


def test_performance_mode_check_returns_reusable_confirmed_image():
    cached = np.zeros((720, 1280, 3), dtype=np.uint8)
    flow = _bare_flow()
    flow.context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    flow.visible = lambda _image, name, *_: name == "ready_button"
    flow.capture = lambda: (_ for _ in ()).throw(
        AssertionError("已有可信准备页帧时不应重复刷新")
    )

    assert flow.ensure_performance_mode_off(initial_image=cached) is cached



@pytest.mark.parametrize(
    ("target", "initial_hue", "target_hue", "start", "end"),
    [
        ("free", 19, 90, (250, 360), (1050, 360)),
        ("legend", 90, 19, (1050, 360), (250, 360)),
    ],
)
def test_endpoint_room_selection_swipes_directly_without_resetting_carousel(
    monkeypatch, target, initial_hue, target_hue, start, end,
):
    flow = _bare_flow()
    flow.context = object()
    flow.settings = {"room_tier": target}
    flow.ensure_room_page = lambda: room_frame(initial_hue)
    flow.capture = lambda: room_frame(target_hue)
    flow.close_sss_guide = lambda: None
    clicks = []
    flow.click = clicks.append
    verifications = []
    flow.verify_room_entry = lambda reason, **kwargs: verifications.append((reason, kwargs))
    swipes = []
    monkeypatch.setattr(
        cooperative_action,
        "_maa_swipe",
        lambda _context, actual_start, actual_end, duration: swipes.append(
            (actual_start, actual_end, duration)
        ),
    )
    monkeypatch.setattr(cooperative_action.time, "sleep", lambda _seconds: None)

    flow.select_normal_room()

    assert swipes == [(start, end, 500)]
    assert clicks == [(1060, 650)]
    assert len(verifications) == 1


def test_room_entry_accepts_stable_departure_from_room_selection_without_narrow_lobby_marker(
    monkeypatch,
):
    selection = np.ones((2, 2, 3), dtype=np.uint8)
    transition = np.zeros((2, 2, 3), dtype=np.uint8)
    frames = iter([selection, transition, transition, transition])
    flow = _bare_flow()
    flow.capture = lambda: next(frames)

    def visible(image, name, threshold=0.9):
        if name == "member_exit_title":
            return False
        if name == "room_search":
            return bool(image.any())
        return False

    flow.visible = visible
    monkeypatch.setattr(cooperative_action.time, "sleep", lambda _seconds: None)

    flow.verify_room_entry("must not be raised")


def test_normal_entry_ignores_stale_room_code_and_stay_setting():
    configure_cooperative_settings({"reset": True, "entry_method": "normal"})
    configure_cooperative_settings({"room_code": "941093"})
    configure_cooperative_settings({"post_live_action": "stay"})
    configure_cooperative_settings({"difficulty": "Special"})
    configure_cooperative_settings({"member_exit_policy": "reconnect"})
    settings = current_cooperative_settings()
    assert settings["entry_method"] == "normal"
    assert settings["room_code"] == "941093"
    assert settings["difficulty"] == "Special"
    assert settings["member_exit_policy"] == "reconnect"
    assert should_stay_in_room(settings) is False


def test_wait_for_preparation_classifies_only_preplay_timeout(monkeypatch):
    clock = [0.0]
    flow = _bare_flow()
    flow.context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    flow.wait_for = lambda names, timeout: (
        clock.__setitem__(0, clock[0] + timeout) or (None, np.zeros((1, 1, 3)))
    )
    reasons = []

    def jump(reason):
        reasons.append(reason)
        raise JumpOutUnavailable(reason)

    flow.jump_after_startup_failure = jump
    monkeypatch.setattr(cooperative_action.time, "monotonic", lambda: clock[0])

    with pytest.raises(RoomPreparationTimeout, match="180秒"):
        flow.wait_for_preparation()

    assert reasons == []


def test_wait_for_preparation_gives_ready_page_independent_60_seconds(monkeypatch):
    clock = [0.0]
    song_selected = [False]
    clicks = []
    flow = _bare_flow()
    flow.context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    flow.guarded_song_choice_click = lambda point: clicks.append(point) or True

    def wait_for(names, timeout):
        if not song_selected[0]:
            clock[0] = 179.0
            song_selected[0] = True
            return "song_unspecified", np.zeros((1, 1, 3))
        if cooperative_action.COOPERATIVE_SONG_CONFIRM_POINT not in clicks:
            return "song_unspecified", np.zeros((1, 1, 3))
        ready_at = 230.0
        if clock[0] + timeout >= ready_at:
            clock[0] = ready_at
            return "ready_button", np.zeros((1, 1, 3))
        clock[0] += timeout
        return None, np.zeros((1, 1, 3))

    flow.wait_for = wait_for
    monkeypatch.setattr(cooperative_action.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        cooperative_action.time,
        "sleep",
        lambda seconds: clock.__setitem__(0, clock[0] + seconds),
    )

    flow.wait_for_preparation()

    assert clicks == [(780, 647), (1068, 647)]
    assert clock[0] == 230.0


@pytest.mark.parametrize("choice", ["unspecified", "random", "current", "manual"])
def test_song_choice_configures_and_resets(choice):
    assert configure_cooperative_settings({"reset": True, "song_choice": choice})["song_choice"] == choice
    assert configure_cooperative_settings({"reset": True})["song_choice"] == "unspecified"


def test_invalid_song_choice_preserves_previous_settings():
    configure_cooperative_settings({"reset": True, "song_choice": "current"})
    with pytest.raises(ValueError, match="歌曲选择"):
        configure_cooperative_settings({"song_choice": "invalid"})
    assert current_cooperative_settings()["song_choice"] == "current"
    configure_cooperative_settings({"reset": True})


@pytest.mark.parametrize("enabled", [False, True])
def test_preconfirmation_resolver_uses_task_loading_guard_snapshot(monkeypatch, enabled):
    monkeypatch.setenv("MAABANGDREAM_COOPERATIVE_MEMBER_LOADING_GUARD_TRIAL", "1")
    monkeypatch.setattr(cooperative_action, "current_live_run", lambda: SimpleNamespace(
        difficulty="Expert", song_level=28, song_title="FIRE BIRD", song_title_confidence=0.9,
    ))
    monkeypatch.setattr(cooperative_action, "LocalChartRepository", lambda *args: object())
    monkeypatch.setattr(cooperative_action, "FinalCoverResolver", lambda **kwargs: SimpleNamespace(**kwargs))
    flow = _bare_flow()
    flow.settings = {"cooperative_member_loading_guard_enabled": enabled}
    assert flow.make_final_cover_entry_resolver().reject_member_loading is enabled


@pytest.mark.parametrize("choice", ["unspecified", "random", "current"])
def test_song_choice_clicks_requested_option_and_pauses_only_once(monkeypatch, choice):
    flow = _bare_flow()
    flow.settings = {"song_choice": choice}
    flow.song_choice_pause_pending = True
    now = [0.0]
    page = ["song_unspecified"]
    clicks = []
    pauses = []
    pause = flow.pause_for_song_filter

    def observed_pause():
        pauses.append(now[0])
        return pause()

    def click(point):
        clicks.append((point, now[0]))
        if point == cooperative_action.COOPERATIVE_SONG_CONFIRM_POINT:
            page[0] = "ready_button"

    flow.pause_for_song_filter = observed_pause
    flow.wait_for = lambda *args, **kwargs: (page[0], None)
    flow.guarded_song_choice_click = lambda point: click(point) or True
    monkeypatch.setattr(cooperative_action.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(cooperative_action.time, "sleep", lambda seconds: now.__setitem__(0, now[0] + seconds))
    for _ in range(2):
        page[0] = "song_unspecified"
        flow.wait_for_preparation()
    expected = {
        "unspecified": [(780, 647), (1068, 647)],
        "random": [(782, 565), (1068, 647)],
        "current": [(1068, 647)],
    }[choice]
    assert [point for point, _ in clicks] == expected * 2
    assert len(pauses) == (0 if choice == "unspecified" else 1)
    assert clicks[0][1] == (0.0 if choice == "unspecified" else 10.0)


@pytest.mark.parametrize("choice", ["random", "current"])
def test_first_round_already_ready_does_not_defer_filter_pause_to_later_round(monkeypatch, choice):
    flow = _bare_flow()
    flow.settings = {"song_choice": choice}
    flow.song_choice_pause_pending = True
    page = ["ready_button"]
    flow.wait_for = lambda *args, **kwargs: (page[0], None)
    flow.pause_for_song_filter = lambda: pytest.fail("筛歌窗口不能顺延至第二轮")

    def click(point):
        if point == cooperative_action.COOPERATIVE_SONG_CONFIRM_POINT:
            page[0] = "ready_button"

    flow.guarded_song_choice_click = lambda point: click(point) or True
    monkeypatch.setattr(cooperative_action.time, "sleep", lambda seconds: None)
    flow.wait_for_preparation()
    page[0] = "song_unspecified"
    flow.wait_for_preparation()
    assert not flow.song_choice_pause_pending


@pytest.mark.parametrize("event", ["stop", "manual-confirm", "member-exit"])
def test_song_filter_observes_changes_before_sending_input(monkeypatch, event):
    flow = _bare_flow()
    flow.settings = {"song_choice": "current"}
    flow.song_choice_pause_pending = True
    now = [0.0]
    clicks = []
    flow.click = clicks.append

    def wait_for(*args, **kwargs):
        if now[0] >= 0.1:
            if event == "member-exit":
                raise MemberExited("协力成员退出房间")
            return "ready_button", None
        return "song_unspecified", None

    def sleeper(seconds):
        now[0] += seconds
        if event == "stop":
            flow.context.tasker.stopping = True

    flow.wait_for = wait_for
    monkeypatch.setattr(cooperative_action.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(cooperative_action.time, "sleep", sleeper)
    if event == "manual-confirm":
        flow.wait_for_preparation()
    else:
        with pytest.raises(InterruptedError if event == "stop" else MemberExited):
            flow.wait_for_preparation()
    assert now[0] == 0.1
    assert clicks == []


def test_song_filter_does_not_click_if_selection_page_disappeared(monkeypatch):
    flow = _bare_flow()
    flow.settings = {"song_choice": "random"}
    flow.song_choice_pause_pending = True
    now = [0.0]
    clicks = []
    flow.click = clicks.append

    def wait_for(*args, **kwargs):
        if kwargs["timeout"] > 0 and now[0] >= 10:
            return "ready_button", None
        return ("song_unspecified" if now[0] == 0 else None), None

    flow.wait_for = wait_for
    monkeypatch.setattr(cooperative_action.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(cooperative_action.time, "sleep", lambda seconds: now.__setitem__(0, now[0] + seconds))
    flow.wait_for_preparation()
    assert clicks == []


def test_private_entry_requires_explicit_entry_selection():
    configure_cooperative_settings({"reset": True, "entry_method": "private"})
    configure_cooperative_settings({"room_code": "941093"})
    configure_cooperative_settings({"post_live_action": "stay"})
    settings = current_cooperative_settings()
    assert settings["entry_method"] == "private"
    assert should_stay_in_room(settings) is True


def test_invalid_cooperative_count_is_rejected_without_corrupting_settings():
    configure_cooperative_settings({"reset": True, "count": 3})
    with pytest.raises(ValueError, match="0到999"):
        configure_cooperative_settings({"count": 1000})
    assert current_cooperative_settings()["count"] == 3


def test_cooperative_play_continues_to_the_jump_out_gate_after_depletion():
    params = cooperative_play_params(
        {
            "difficulty": "Hard",
            "debug_recording": False,
            "diagnostic_trace": False, "opening_recording": False, "adaptive_diagnostics": False}
    )
    assert MEMBER_DOWNLOAD_TIMEOUT_SECONDS == 60.0
    assert cooperative_action.ROOM_SONG_CHOICE_TIMEOUT_SECONDS == 180.0
    assert cooperative_action.SONG_CHOICE_TO_READY_TIMEOUT_SECONDS == 60.0
    assert params["startup_timeout_seconds"] == 60
    assert params["completion_missing_frames"] == 30
    assert params["continue_after_life_depleted"] is True
    assert params["require_completion"] is True
    assert params["run_mode"] == "cooperative"
    assert params["diagnostic_trace"] is False
    assert params["confirm_final_cover"] is True
    assert params["native_prearm_deferred"] is True


def test_cooperative_play_uses_effective_fallback_difficulty():
    params = cooperative_play_params(
        {
            "difficulty": "Special",
            "debug_recording": False,
            "diagnostic_trace": False, "opening_recording": False, "adaptive_diagnostics": False},
        effective_difficulty="Expert",
    )

    assert params["difficulty"] == "Expert"


def test_cooperative_prepare_falls_back_special_to_effective_expert(monkeypatch):
    difficulty_params = []
    performance_params = []
    cached = np.zeros((720, 1280, 3), dtype=np.uint8)
    reused = []

    class DifficultyAction:
        def run_for_cooperative(self, _context, argv, **_kwargs):
            params = json.loads(argv.custom_action_param)
            difficulty_params.append(params)
            reset_live_run(
                mode="cooperative",
                difficulty="Expert",
                requested_difficulty="Special",
                prepared_for_play=True,
            )
            return True

    class PerformanceGate:
        def run_for_cooperative(self, _context, argv, **_kwargs):
            performance_params.append(json.loads(argv.custom_action_param))
            update_live_run(cooperative_prestart_image=cached, cooperative_prestart_captured_at=42.5)
            return True

    monkeypatch.setattr(
        cooperative_action, "RealtimeDifficultySelect", DifficultyAction
    )
    monkeypatch.setattr(
        cooperative_action, "RealtimePerformanceSettingsGate", PerformanceGate
    )
    flow = _bare_flow()
    flow.context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    flow.settings = {
        "difficulty": "Special",
        "debug_recording": False, "opening_recording": False, "adaptive_diagnostics": False}
    flow.ensure_performance_mode_off = lambda initial_image=None: (
        reused.append(("mode", initial_image)),
        initial_image,
    )[1]
    flow.ready_up_and_verify = lambda initial_image=None: (
        reused.append(("ready", initial_image)),
        "black",
    )[1]

    flow._last_capture_timestamp=9.0
    flow._capture_preparation_page = lambda: cached
    flow.prepare()
    assert flow._last_capture_timestamp==42.5

    assert difficulty_params[0]["fallback_difficulties"] == ["Expert"]
    assert difficulty_params[0]["song_title_roi"] == [105, 535, 430, 52]
    assert performance_params[0]["difficulty"] == "Expert"
    assert performance_params[0]["cache_preparation_image"] is True
    assert flow.effective_difficulty == "Expert"
    assert reused == [("mode", cached), ("ready", cached)]


def test_cooperative_interface_exposes_requested_modes_and_five_difficulties():
    interface = load(ROOT / "interface.json")
    task = next(task for task in interface["task"] if task["name"] == "CooperativeLive")
    assert task["entry"] == "CooperativeLive"
    assert task["option"] == [
        "CooperativeEntryMethod",
        "CooperativeDifficulty",
        "CooperativeCount",
        "CooperativeSongChoice",
        "CooperativeDebug",
        "CooperativeDisconnectJump",
        "CooperativeLiveStaminaRefill",
    ]
    options = interface["option"]
    assert [case["name"] for case in options["CooperativeEntryMethod"]["cases"]] == [
        "Normal", "HostInviteAll", "Friend", "Private",
    ]
    private_case = next(case for case in options["CooperativeEntryMethod"]["cases"] if case["name"] == "Private")
    assert options["CooperativeEntryMethod"]["cases"][0]["option"] == [
        "CooperativeRoomTier"
    ]
    assert options["CooperativeEntryMethod"]["cases"][1]["option"] == [
        "CooperativePostLiveAction"
    ]
    assert private_case["option"] == [
        "CooperativeRoomCode", "CooperativePostLiveAction"
    ]
    assert [case["name"] for case in options["CooperativeRoomTier"]["cases"]] == [
        "Free", "Beginner", "Chief", "Legend",
    ]
    assert [case["name"] for case in options["CooperativeDifficulty"]["cases"]] == [
        "Easy", "Normal", "Hard", "Expert", "Special",
    ]
    for case in options["CooperativeDifficulty"]["cases"]:
        assert case["pipeline_override"]["CooperativeSpeedSettingsGate"][
            "custom_action_param"
        ] == {
            "entry_mode": "home",
            "difficulty": case["name"],
            "require_profile": True,
            "dpi": 240,
            "game_fps": 60,
            "render_quality": "standard",
        }
    assert [
        case["name"] for case in options["CooperativeDisconnectJump"]["cases"]
    ] == ["Off", "On"]
    assert (
        options["CooperativeDisconnectJump"]["cases"][1]["pipeline_override"]
        == {
            "CooperativeDisconnectJumpConfigure": {
                "custom_action_param": {"disconnect_jump_enabled": True}
            }
        }
    )
    assert set(COOPERATIVE_DIFFICULTY_TARGETS) == {
        "Easy", "Normal", "Hard", "Expert", "Special",
    }
    assert [
        case["name"] for case in options["CooperativeMemberExitPolicy"]["cases"]
    ] == ["Fail", "Reconnect"]
    debug = options["CooperativeDebug"]
    assert debug["default_case"] == "Adaptive"
    assert [case["name"] for case in debug["cases"]] == [
        "Light", "Off", "Full", "Opening", "Adaptive",
    ]
    params = {
        case["name"]: case["pipeline_override"]["CooperativeDebugConfigure"][
            "custom_action_param"
        ]
        for case in debug["cases"]
    }
    assert params == {
        "Light": {"debug_recording": False, "diagnostic_trace": True, "opening_recording": False, "adaptive_diagnostics": False},
        "Off": {"debug_recording": False, "diagnostic_trace": False, "opening_recording": False, "adaptive_diagnostics": False},
        "Full": {"debug_recording": True, "diagnostic_trace": True, "opening_recording": False, "adaptive_diagnostics": False},
        "Opening": {"debug_recording": False, "diagnostic_trace": True, "opening_recording": True, "adaptive_diagnostics": False},
        "Adaptive": {"debug_recording": False, "diagnostic_trace": True, "opening_recording": True, "adaptive_diagnostics": True},
    }
    room_code = options["CooperativeRoomCode"]
    assert "description" not in room_code
    assert room_code["inputs"][0]["label"] == "输入房间号（六位）"
    assert room_code["inputs"][0]["verify"] == r"^(?:|[0-9]{6})$"
    count = options["CooperativeCount"]
    assert count["inputs"][0]["verify"] == r"^(?:0|[1-9][0-9]{0,2})$"
    assert count["pipeline_override"]["CooperativeCountConfigure"][
        "custom_action_param"
    ] == {"count": "{Count}"}
    post_live = options["CooperativePostLiveAction"]
    assert post_live["default_case"] == "Exit"
    assert [case["name"] for case in post_live["cases"]] == ["Exit", "Stay"]
    stay_override = post_live["cases"][1]["pipeline_override"]
    assert stay_override["CooperativePostLiveConfigure"][
        "custom_action_param"
    ] == {"post_live_action": "stay"}
    assert "CooperativeRun" not in stay_override


def test_cooperative_pipeline_is_one_round_and_backs_out_of_repeat_popup():
    nodes = load(ROOT / "resource" / "pipeline" / "cooperative_live.json")
    assert nodes["CooperativeLive"]["next"] == ["CooperativeProcessConflictGuard"]
    assert nodes["CooperativeDisconnectJumpConfigure"]["next"] == [
        "CooperativeSpeedSettingsGate"
    ]
    assert nodes["CooperativeSpeedSettingsGate"]["custom_action"] == (
        "RealtimeGameSpeedSettingsGate"
    )
    assert nodes["CooperativeSpeedSettingsGate"]["next"] == [
        "CooperativeHomeLive"
    ]
    assert nodes["CooperativeRun"]["next"] == ["CooperativeReturnHome"]
    assert nodes["CooperativeReturnHome"]["next"] == ["CooperativeComplete"]
    assert nodes["CooperativeReturnHome"]["custom_action"] == (
        "CooperativeLiveFinalize"
    )
    assert nodes["CooperativeCountConfigure"]["custom_action_param"] == {
        "count": 1
    }
    assert "max_hit" not in nodes["CooperativeRun"]
    params = nodes["CooperativeReturnHome"]["custom_action_param"]
    assert params["back_only"] is True
    assert "CooperativeRepeatRoomPopup" not in params["back_only_click_nodes"]
    assert params["back_acceleration_click_point"] == [1279, 719]
    assert nodes["CooperativeRepeatRoomPopup"]["template"] == (
        "cooperative/repeat_room_title.png"
    )


def test_cooperative_home_live_click_reuses_the_known_good_navigation_contract():
    cooperative = load(ROOT / "resource" / "pipeline" / "cooperative_live.json")
    realtime = load(ROOT / "resource" / "pipeline" / "realtime_multi_live.json")
    shared_fields = {
        "recognition",
        "template",
        "threshold",
        "action",
        "custom_action",
        "target",
        "post_delay",
    }
    cooperative_home = cooperative["CooperativeHomeLive"]
    realtime_home = realtime["RealtimeLiveHomeLive"]
    assert {
        key: cooperative_home[key] for key in shared_fields
    } == {
        key: realtime_home[key] for key in shared_fields
    }


def test_cooperative_templates_are_deployed_and_nonempty():
    image_dir = ROOT / "resource" / "image" / "cooperative"
    required = {
        "live_entry.png",
        "live_entry_compact.png",
        "room_search.png",
        "search_private.png",
        "search_friend.png",
        "friend_invite_title.png",
        "private_room_title.png",
        "room_wait.png",
        "song_unspecified.png",
        "song_random.png",
        "member_loading_icon.png",
        "ready_button.png",
        "member_exit_title.png",
        "connect_failed_body.png",
        "repeat_room_title.png",
        "sss_guide_close.png",
        "disconnect_continue_body.png",
        "disconnect_confirm_body.png",
        "room_match_wait.png",
    }
    assert required == {path.name for path in image_dir.glob("*.png")}
    assert all(
        cv2.imread(str(image_dir / name), cv2.IMREAD_COLOR) is not None
        for name in required
    )


def test_member_exit_old_fail_policy_recovers_without_round_credit():
    flow = _bare_flow()
    flow.settings = {"member_exit_policy": "fail", "max_reconnects": 3}
    calls = []
    outcomes = iter([MemberExited(), True])
    def attempt(reuse_room=False):
        result = next(outcomes)
        if isinstance(result, Exception):
            raise result
        return result
    flow.run_attempt = attempt
    flow.dismiss_member_exit = lambda: calls.append("dismiss")
    flow.return_to_room_selection = lambda: calls.append("reconnect")
    assert flow.run() is True
    assert calls == ["dismiss", "reconnect"]


def test_member_exit_reconnect_is_bounded_and_reuses_original_route():
    flow = _bare_flow()
    flow.settings = {"member_exit_policy": "reconnect", "max_reconnects": 3}
    attempts = iter([MemberExited(), MemberExited(), True])
    calls = []

    def run_attempt(reuse_room=False):
        outcome = next(attempts)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    flow.run_attempt = run_attempt
    flow.dismiss_member_exit = lambda: calls.append("dismiss")
    flow.return_to_room_selection = lambda: calls.append("room")
    assert flow.run() is True
    assert calls == ["dismiss", "room", "dismiss", "room"]


def test_member_exit_reconnect_recovers_via_home_when_result_pages_stuck():
    flow = _bare_flow()
    flow.settings = {"member_exit_policy": "reconnect", "max_reconnects": 3}
    attempts = iter([MemberExited(), True])
    recoveries = []

    def run_attempt(reuse_room=False):
        outcome = next(attempts)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    flow.run_attempt = run_attempt
    flow.dismiss_member_exit = lambda: None
    flow.return_to_room_selection = lambda: (
        _ for _ in ()
    ).throw(RuntimeError("未识别协力房间选择页"))
    flow.recover_room_preparation_timeout = lambda reason: recoveries.append(reason)

    assert flow.run() is True
    assert len(recoveries) == 1
    assert "未识别协力房间选择页" in recoveries[0]


def test_post_score_navigation_failure_recovers_and_continues_next_round():
    flow = _bare_flow()
    flow.settings = {
        "entry_method": "normal",
        "post_live_action": "exit",
        "count": 2,
        "member_exit_policy": "fail",
        "max_reconnects": 3,
    }
    attempts = []
    recoveries = []
    navigation_failures = iter([RuntimeError("结算后未返回房间")])
    flow.run_attempt = lambda reuse_room=False: (
        attempts.append(reuse_room) or True
    )

    def return_to_room_selection():
        raise next(navigation_failures)

    flow.return_to_room_selection = return_to_room_selection
    flow.recover_after_play_failure = lambda reason: recoveries.append(reason)

    assert flow.run() is True
    assert attempts == [False, False]
    assert len(recoveries) == 1


def test_stay_in_room_failure_finishes_last_round_instead_of_stopping():
    flow = _bare_flow()
    flow.settings = {
        "entry_method": "friend",
        "post_live_action": "stay",
        "count": 1,
        "member_exit_policy": "fail",
        "max_reconnects": 3,
    }
    recoveries = []
    flow.run_attempt = lambda reuse_room=False: True
    flow.stay_in_room = lambda: (
        _ for _ in ()
    ).throw(RuntimeError("未出现是否留在同一房间的提示"))
    flow.recover_after_play_failure = lambda reason: recoveries.append(reason)

    assert flow.run() is True
    assert recoveries == []


def test_completed_last_round_member_exit_dismiss_failure_is_nonfatal():
    flow = _bare_flow()
    flow.settings = {
        "entry_method": "friend",
        "post_live_action": "stay",
        "count": 1,
        "member_exit_policy": "reconnect",
        "max_reconnects": 3,
    }
    flow.run_attempt = lambda reuse_room=False: True
    flow.stay_in_room = lambda: (_ for _ in ()).throw(MemberExited())
    flow.dismiss_member_exit = lambda: (_ for _ in ()).throw(
        RuntimeError("成员退出提示识别失败")
    )

    assert flow.run() is True


def test_transient_play_failure_retries_the_whole_cooperative_round():
    flow = _bare_flow()
    flow.settings = {
        "entry_method": "normal",
        "post_live_action": "exit",
        "count": 1,
        "member_exit_policy": "fail",
        "max_reconnects": 3,
        "play_failure_retry_count": 1,
    }
    outcomes = iter([False, True])
    attempts = []
    recoveries = []
    flow.progress_callback = None
    flow.run_attempt = lambda reuse_room=False: (
        attempts.append(reuse_room) or next(outcomes)
    )
    flow.recover_after_play_failure = lambda reason: recoveries.append(reason)

    assert flow.run() is True
    assert attempts == [False, False]
    assert len(recoveries) == 1


def test_transient_play_exception_stops_after_retry_budget():
    flow = _bare_flow()
    flow.settings = {
        "entry_method": "normal",
        "post_live_action": "exit",
        "count": 1,
        "member_exit_policy": "fail",
        "max_reconnects": 3,
        "play_failure_retry_count": 1,
    }
    attempts = []
    recoveries = []
    flow.progress_callback = None

    def fail(reuse_room=False):
        attempts.append(reuse_room)
        raise RuntimeError("temporary capture failure")

    flow.run_attempt = fail
    flow.recover_after_play_failure = lambda reason: recoveries.append(reason)

    with pytest.raises(RuntimeError, match="temporary capture failure"):
        flow.run()
    assert attempts == [False, False]
    assert len(recoveries) == 1


def test_final_cover_identity_conflict_stops_without_retry():
    flow = _bare_flow()
    flow.settings = {
        "entry_method": "normal",
        "post_live_action": "exit",
        "count": 1,
        "member_exit_policy": "fail",
        "max_reconnects": 3,
        "play_failure_retry_count": 1,
    }
    attempts = []
    recoveries = []
    jumps = []
    flow.progress_callback = None

    def fail(reuse_room=False):
        attempts.append(reuse_room)
        raise FinalCoverIdentityConflict(
            "最终封面歌曲身份冲突：final cover song title conflicts with selected chart"
        )

    flow.run_attempt = fail
    flow.recover_after_play_failure = lambda reason: recoveries.append(reason)

    def jump(reason):
        jumps.append(reason)
        raise JumpOutUnavailable(reason)

    flow.jump_after_startup_failure = jump

    assert flow.run() is False
    assert attempts == [False]
    assert recoveries == []
    assert len(jumps) == 1
    assert "FinalCoverIdentityConflict" in jumps[0]


def test_final_cover_timeout_jumps_after_retry_budget():
    flow = _bare_flow()
    flow.settings = {
        "entry_method": "normal",
        "post_live_action": "exit",
        "count": 1,
        "member_exit_policy": "fail",
        "max_reconnects": 3,
        "play_failure_retry_count": 1,
    }
    attempts = []
    recoveries = []
    jumps = []
    flow.progress_callback = None

    def fail(reuse_room=False):
        attempts.append(reuse_room)
        raise cooperative_action.FinalCoverStartupFailure(
            "最终封面确认超时：60 秒内未确认本局歌曲封面与标题："
            "waiting for stable final cover jacket；未启动演奏输入"
        )

    flow.run_attempt = fail
    flow.recover_after_play_failure = lambda reason: recoveries.append(reason)

    def jump(reason):
        jumps.append(reason)
        raise JumpOutUnavailable(reason)

    flow.jump_after_startup_failure = jump

    assert flow.run() is False
    assert attempts == [False, False]
    assert len(recoveries) == 1
    assert len(jumps) == 1


def test_download_timeout_invokes_jump_instead_of_starting_engine():
    flow = _bare_flow()
    flow.wait_for = lambda names, timeout, interval: (None, np.zeros((1, 1, 3)))
    jumped = []

    def jump():
        jumped.append(True)
        raise RuntimeError("jumped")

    flow.jump_after_download_timeout = jump
    with pytest.raises(RuntimeError, match="jumped"):
        flow.wait_for_playfield()
    assert jumped == [True]


def test_capture_uses_shared_safe_refresh_instead_of_cached_reverse_controller(
    monkeypatch,
):
    class ReverseControllerMustNotBeUsed:
        def post_screencap(self):
            raise OSError(
                "exception: access violation reading 0xFFFFFFFFFFFFFFFF"
            )

    context = SimpleNamespace(
        tasker=SimpleNamespace(
            stopping=False,
            controller=ReverseControllerMustNotBeUsed(),
        )
    )
    expected = np.zeros((720, 1280, 3), dtype=np.uint8)
    refreshes = []

    def safe_refresh(actual_context):
        refreshes.append(actual_context)
        return expected

    monkeypatch.setattr(
        cooperative_action,
        "capture_image",
        safe_refresh,
        raising=False,
    )
    flow = _bare_flow()
    flow.context = context

    assert flow.capture() is expected
    assert refreshes == [context]


def test_access_violation_is_not_masked_by_a_second_screenshot_attempt():
    flow = _bare_flow()
    captures = []
    flow.enter_room = lambda: (_ for _ in ()).throw(
        OSError("exception: access violation reading 0xFFFFFFFFFFFFFFFF")
    )
    flow.capture = lambda: captures.append(True)

    with pytest.raises(OSError, match="access violation"):
        flow.run_attempt()

    assert captures == []


def test_private_room_accepts_six_digit_code_and_types_it(monkeypatch):
    class Job:
        def wait(self):
            return self

    class Controller:
        def __init__(self):
            self.inputs = []

        def post_input_text(self, value):
            self.inputs.append(value)
            return Job()

    controller = Controller()
    flow = _bare_flow()
    flow.context = SimpleNamespace(
        tasker=SimpleNamespace(stopping=False, controller=controller)
    )
    flow.settings = {"room_code": "941093"}
    flow.open_room_search = lambda: None
    flow.wait_for = lambda names, timeout: (
        "private_room_title",
        np.zeros((720, 1280, 3), dtype=np.uint8),
    )
    flow.verify_room_entry = lambda _reason: None
    clicks = []
    flow.click = clicks.append
    monkeypatch.setattr(cooperative_action, "require_game_foreground", lambda _c: None)
    monkeypatch.setattr(cooperative_action.time, "sleep", lambda _seconds: None)

    flow.enter_private_room()

    assert controller.inputs == ["941093"]
    assert clicks == [(635, 528), (640, 370), (767, 474)]


def test_stay_in_room_confirms_repeat_popup_and_verifies_lobby(monkeypatch):
    flow = _bare_flow()
    flow.settings = {"entry_method": "friend"}
    states = iter(["repeat_room_title", "room_wait"])
    flow.wait_for = lambda names, timeout, **kwargs: (
        next(states),
        np.zeros((720, 1280, 3), dtype=np.uint8),
    )
    clicks = []
    flow.click = clicks.append
    monkeypatch.setattr(cooperative_action.time, "sleep", lambda _seconds: None)

    flow.stay_in_room()

    assert clicks == [(768, 447)]


def test_play_uses_realtime_result_navigator_without_a_second_pggbm_wait(monkeypatch):
    calls = []

    class Play:
        def run_for_flow(self, _context, _argv):
            calls.append("realtime")
            return True

    monkeypatch.setattr(cooperative_action, "RealtimeProfilePlay", Play)
    flow = _bare_flow()
    flow.context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    flow.settings = cooperative_action.DEFAULT_SETTINGS.copy()

    assert flow.play() is True
    assert calls == ["realtime"]


def test_run_attempt_starts_cover_observer_before_waiting_for_playfield():
    flow = _bare_flow()
    calls = []
    flow.enter_room = lambda: calls.append("enter")
    flow.wait_for_preparation = lambda: calls.append("prepare-wait")
    flow.prepare = lambda: calls.append("prepare")
    flow.wait_for_playfield = lambda: calls.append("playfield-wait")
    flow.play = lambda: calls.append("play") or True

    assert flow.run_attempt() is True
    assert calls == ["enter", "prepare-wait", "prepare", "play"]


def test_stay_in_room_rechecks_repeat_popup_after_every_accelerated_back(monkeypatch):
    class Job:
        def wait(self):
            return self

    class Controller:
        def __init__(self, actions):
            self.actions = actions

        def post_click(self, x, y):
            self.actions.append(("click", (x, y)))
            return Job()

        def post_click_key(self, key):
            self.actions.append(("key", key))
            return Job()

    actions = []
    controller = Controller(actions)
    flow = _bare_flow()
    flow.context = SimpleNamespace(
        tasker=SimpleNamespace(stopping=False, controller=controller)
    )
    flow.settings = {"entry_method": "private"}
    # There can be any number and kind of result pages between the settled
    # cooperative score and the repeat-room popup.
    states = iter([None, None, None, "repeat_room_title", "room_wait"])
    flow.wait_for = lambda names, timeout, **kwargs: (
        next(states),
        np.zeros((720, 1280, 3), dtype=np.uint8),
    )
    flow.click = lambda point: actions.append(("click", point))
    flow.pipeline_box = lambda _image, _node: None
    monkeypatch.setattr(cooperative_action.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(
        cooperative_action,
        "require_game_foreground",
        lambda _controller: None,
    )

    flow.stay_in_room()

    assert actions == [
        ("click", (1279, 719)),
        ("key", 4),
        ("click", (1279, 719)),
        ("click", (1279, 719)),
        ("key", 4),
        ("click", (1279, 719)),
        ("click", (768, 447)),
    ]


def test_return_to_room_selection_accelerates_each_page_without_extra_match(
    monkeypatch,
):
    class Job:
        def wait(self):
            return self

    actions = []

    class Controller:
        def post_click(self, x, y):
            actions.append(("click", (x, y)))
            return Job()

        def post_click_key(self, key):
            actions.append(("key", key))
            return Job()

    flow = _bare_flow()
    flow.context = SimpleNamespace(
        tasker=SimpleNamespace(stopping=False, controller=Controller())
    )
    states = iter([None, "room_search"])
    flow.wait_for = lambda names, timeout, **kwargs: (
        next(states),
        np.zeros((720, 1280, 3), dtype=np.uint8),
    )
    flow.click = lambda point: actions.append(("click", point))
    flow.pipeline_box = lambda _image, _node: None
    monkeypatch.setattr(
        cooperative_action,
        "require_game_foreground",
        lambda _controller: None,
    )

    flow.return_to_room_selection()

    assert actions == [
        ("click", (1279, 719)),
        ("key", 4),
        ("click", (1279, 719)),
    ]


def test_post_score_wait_ignores_member_exit_template(monkeypatch):
    flow = _bare_flow()
    flow.context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    flow.capture = lambda: np.zeros((720, 1280, 3), dtype=np.uint8)

    def visible(image, name, threshold=0.9):
        return name == "member_exit_title"

    flow.visible = visible
    flow.pipeline_box = lambda image, node: None
    monkeypatch.setattr(cooperative_action.time, "sleep", lambda _seconds: None)

    assert flow.wait_for_post_score_destination(
        ("room_search", "live_entry"),
        timeout=0.01,
    ) is None


def test_post_score_cycle_finishes_second_safe_click_before_recognition(
    monkeypatch,
):
    actions = []

    class Job:
        def wait(self):
            return self

    class Controller:
        def post_click(self, x, y):
            actions.append(("click", (x, y)))
            return Job()

        def post_click_key(self, key):
            actions.append(("key", key))
            return Job()

    flow = _bare_flow()
    flow.context = SimpleNamespace(
        tasker=SimpleNamespace(stopping=False, controller=Controller())
    )
    monkeypatch.setattr(
        cooperative_action,
        "require_game_foreground",
        lambda _controller: None,
    )

    def recognise(_names, *, timeout):
        actions.append(("recognise", timeout))
        return "room_search"

    flow.wait_for_post_score_destination = recognise

    assert flow.advance_post_score_once(("room_search",), inspect_timeout=2.0) == (
        "room_search"
    )
    assert actions == [
        ("click", cooperative_action.RESULT_ANIMATION_SKIP_POINT),
        ("key", 4),
        ("click", cooperative_action.RESULT_ANIMATION_SKIP_POINT),
        ("recognise", 2.0),
    ]


@pytest.mark.parametrize("stay", [False, True])
def test_post_score_story_chain_does_not_cancel_confirm_or_wait_for_exit(stay):
    flow = _bare_flow()
    actions = []
    class Job:
        def wait(self):
            return self
    class Controller:
        def post_click_key(self, key):
            actions.append(("key", key))
            return Job()
    flow.context = SimpleNamespace(
        tasker=SimpleNamespace(stopping=False, controller=Controller())
    )
    flow.settings = {"entry_method": "private"}
    frames = iter(["menu", "skip", "confirm", "exit", "room_wait"])
    flow.capture = lambda: next(frames)
    flow.visible = lambda image, name, threshold=0.9: (
        image == "exit" and name == ("repeat_room_title" if stay else "room_search")
        or image == "room_wait" and name == "room_wait"
    )
    story = {"menu": "AutoLiveStoryMenu", "skip": "AutoLiveStorySkip",
             "confirm": "AutoLiveStorySkipConfirmLarge"}
    flow.pipeline_box = lambda image, node: (
        SimpleNamespace(x=10, y=20, w=20, h=10)
        if story.get(image) == node else None
    )
    flow.click = lambda point: actions.append(("click", point))
    if stay:
        flow.stay_in_room()
    else:
        flow.return_to_room_selection()
    assert actions[:3] == [("click", (20, 25))] * 3
    assert not any(kind == "key" for kind, _ in actions)


def test_post_score_exit_checks_one_frame_without_nested_timeout():
    flow = _bare_flow()
    seen = []
    def wait_for(names, *, timeout, detect_member_exit):
        seen.append((timeout, detect_member_exit, flow._post_score_refresh))
        return "room_search", None
    flow.wait_for = wait_for
    assert flow.wait_for_post_score_destination(("room_search",), timeout=2) == "room_search"
    assert seen == [(0.0, False, True)]
    assert flow._post_score_refresh is False


@pytest.mark.parametrize("animation_pending", [False, True])
def test_post_score_cancel_consumes_home_evidence_without_another_back(animation_pending):
    flow = _bare_flow()
    actions = []
    flow.wait_for = lambda *args, **kwargs: (None, "quit")
    flow.pipeline_box = lambda image, node: (
        SimpleNamespace(x=360, y=510, w=560, h=140)
        if image == "quit" and node == "QuitConfirmCancel" else None
    )
    flow.click = actions.append
    flow.capture = lambda: "quit" if animation_pending else "home"
    state = flow.wait_for_post_score_destination(("room_search",), timeout=2)
    assert state == ("story" if animation_pending else "home")
    assert actions == [(640, 580)]
    if animation_pending:
        # 下一帧主页模板仍漏识别，也应消费之前的弹窗证据而不重新按返回。
        flow.wait_for = lambda *args, **kwargs: (None, "home")
        assert flow.wait_for_post_score_destination(("room_search",), timeout=2) == "home"
        assert actions == [(640, 580)]
    assert flow._post_score_refresh is False


def test_stop_after_quit_cancel_does_not_recognize_a_home_terminal():
    flow = _bare_flow()
    flow.wait_for = lambda *args, **kwargs: (None, "quit")
    flow.pipeline_box = lambda image, node: (
        SimpleNamespace(x=360, y=510, w=560, h=140)
        if node == "QuitConfirmCancel" else None
    )
    flow.click = lambda point: setattr(flow.context.tasker, "stopping", True)

    def capture():
        assert flow.stopped()
        raise InterruptedError("用户已停止任务")

    flow.capture = capture
    with pytest.raises(InterruptedError):
        flow.wait_for_post_score_destination(("room_search",), timeout=2)
    assert flow._post_score_refresh is False


def test_return_to_room_selection_recognizes_home_and_reenters_before_next_round(
    monkeypatch,
):
    class Job:
        def wait(self):
            return self

    actions = []

    class Controller:
        def post_click(self, x, y):
            actions.append(("click", (x, y)))
            return Job()

        def post_click_key(self, key):
            actions.append(("key", key))
            return Job()

    flow = _bare_flow()
    flow.context = SimpleNamespace(
        tasker=SimpleNamespace(stopping=False, controller=Controller())
    )
    unknown = np.zeros((1, 1, 3), dtype=np.uint8)
    home = np.ones((1, 1, 3), dtype=np.uint8)
    frames = iter([(None, unknown), (None, home)])
    flow.wait_for = lambda names, timeout, **kwargs: next(frames)
    flow.pipeline_box = lambda image, node: (
        SimpleNamespace(x=0, y=0, w=1, h=1)
        if image is home and node == "CooperativeHomeMarker"
        else None
    )
    flow.click = lambda point: actions.append(("click", point))
    reentries = []
    flow.navigate_to_cooperative_room_selection = reentries.append
    monkeypatch.setattr(
        cooperative_action,
        "require_game_foreground",
        lambda _controller: None,
    )

    flow.return_to_room_selection()

    assert actions == [
        ("click", (1279, 719)),
        ("key", 4),
        ("click", (1279, 719)),
    ]
    assert reentries == ["home"]


def test_home_reentry_explicitly_opens_live_and_cooperative_room_selection(
    monkeypatch,
):
    frames = iter(["home", "live-select", "room-selection"])
    clicks = []
    flow = _bare_flow()
    flow.capture = lambda: next(frames)
    flow.click = clicks.append
    flow.visible = lambda image, name, threshold=0.9: (
        (image == "live-select" and name == "live_entry")
        or (image == "room-selection" and name == "room_search")
    )
    flow.pipeline_box = lambda image, node: (
        SimpleNamespace(x=0, y=0, w=1, h=1)
        if image == "home" and node == "CooperativeHomeMarker"
        else None
    )
    flow.template_box = lambda image, name, threshold=0.9: (
        (975, 448, 170, 78)
        if image == "live-select" and name == "live_entry"
        else None
    )
    monkeypatch.setattr(cooperative_action.time, "sleep", lambda _seconds: None)

    flow.navigate_to_cooperative_room_selection("home")

    assert clicks == [(1175, 645), (1060, 487)]


def test_normal_matching_count_stops_without_extra_match_or_stay():
    flow = _bare_flow()
    flow.settings = {
        "entry_method": "normal",
        "room_code": "941093",
        "post_live_action": "stay",
        "count": 2,
        "member_exit_policy": "fail",
        "max_reconnects": 3,
    }
    reuse_flags = []
    progress = []
    returns = []
    flow.progress_callback = lambda completed, total: progress.append(
        (completed, total)
    )
    flow.run_attempt = lambda reuse_room=False: reuse_flags.append(reuse_room) or True
    flow.return_to_room_selection = lambda: returns.append(True)
    flow.stay_in_room = lambda: pytest.fail("normal matching must ignore stay")

    assert flow.run() is True
    assert reuse_flags == [False, False]
    assert returns == [True]
    assert progress == [(1, 2), (2, 2)]


def test_private_stay_reuses_room_until_requested_count_is_complete():
    flow = _bare_flow()
    flow.settings = {
        "entry_method": "private",
        "room_code": "941093",
        "post_live_action": "stay",
        "count": 3,
        "member_exit_policy": "fail",
        "max_reconnects": 3,
    }
    reuse_flags = []
    stays = []
    progress = []
    flow.progress_callback = lambda completed, total: progress.append(
        (completed, total)
    )
    flow.run_attempt = lambda reuse_room=False: reuse_flags.append(reuse_room) or True
    flow.stay_in_room = lambda: stays.append(True)
    flow.return_to_room_selection = lambda: pytest.fail(
        "stay mode must not leave and re-enter the room"
    )

    assert flow.run() is True
    assert reuse_flags == [False, True, True]
    assert stays == [True, True, True]
    assert progress == [(1, 3), (2, 3), (3, 3)]


def test_finalize_normal_matching_ignores_stay_and_returns_home(monkeypatch):
    configure_cooperative_settings(
        {"reset": True, "entry_method": "normal", "post_live_action": "stay"}
    )
    calls = []

    class Recover:
        def run(self, context, argv):
            calls.append((context, argv))
            return True

    monkeypatch.setattr(cooperative_action, "CommonRecover", Recover)
    context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    argv = SimpleNamespace(custom_action_param="{}")

    assert CooperativeLiveFinalize().run(context, argv) is True
    assert calls == [(context, argv)]


def test_finalize_private_stay_does_not_leave_or_reenter_room(monkeypatch):
    configure_cooperative_settings(
        {"reset": True, "entry_method": "private", "post_live_action": "stay"}
    )

    class RecoverMustNotRun:
        def run(self, _context, _argv):
            raise AssertionError("completed stay mode must not return home")

    monkeypatch.setattr(cooperative_action, "CommonRecover", RecoverMustNotRun)
    context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))

    assert CooperativeLiveFinalize().run(
        context, SimpleNamespace(custom_action_param="{}")
    ) is True


def _preflight_fakes(reason: str | None = None):
    """构造预检所需的假 store / controller / context。"""
    class Job:
        def __init__(self, value):
            self._value = value

        def wait(self):
            return self

        def get(self):
            return self._value

    class FakeStore:
        def __init__(self, root):
            self.root = root

        def runtime_options(self):
            return {}

        def resolve_latest_for_environment(self, *, difficulty, current_signature):
            if reason is not None:
                raise ValueError(reason)
            return object()

    class Controller:
        def post_screencap(self):
            return Job(np.zeros((720, 1280, 3), dtype=np.uint8))

    class Tasker:
        controller = Controller()
        stopping = False

    class Ctx:
        tasker = Tasker()

    return FakeStore, Ctx()


def test_profile_preflight_reports_env_mismatch_before_navigation(monkeypatch):
    fake_store, context = _preflight_fakes(
        reason="钉选 Profile 与当前非流速环境不匹配：DPI 240 ≠ 320"
    )
    monkeypatch.setattr(cooperative_action, "RealtimeProfileStore", fake_store)

    reason = cooperative_profile_preflight(context, "Expert")

    assert reason is not None
    assert "开局前" in reason
    assert "DPI 240 ≠ 320" in reason


def test_profile_preflight_passes_when_environment_matches(monkeypatch):
    fake_store, context = _preflight_fakes(reason=None)
    monkeypatch.setattr(cooperative_action, "RealtimeProfileStore", fake_store)

    assert cooperative_profile_preflight(context, "Expert") is None


def test_live_action_fails_immediately_on_preflight_error(monkeypatch):
    monkeypatch.setattr(
        cooperative_action,
        "current_cooperative_settings",
        lambda: {"difficulty": "Expert"},
    )

    class FakeStore:
        def __init__(self, root):
            pass

        def runtime_options(self):
            return {"play_failure_retry_count": 2, "cooperative_member_loading_guard_enabled": True}

    monkeypatch.setattr(cooperative_action, "RealtimeProfileStore", FakeStore)
    monkeypatch.setattr(
        cooperative_action,
        "cooperative_profile_preflight",
        lambda context, difficulty: (
            "开局前 Profile 环境校验失败：TAP EFFECT 1 ≠ 4"
        ),
    )
    failures = []
    monkeypatch.setattr(
        cooperative_action, "record_failure_reason", failures.append
    )
    context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))

    assert CooperativeLiveAction().run(
        context, SimpleNamespace(custom_action_param="{}")
    ) is False
    assert failures == ["开局前 Profile 环境校验失败：TAP EFFECT 1 ≠ 4"]


def test_performance_mode_evidence_uses_unicode_safe_writer(monkeypatch, tmp_path):
    flow = _bare_flow()
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    monkeypatch.setattr(cooperative_action, "PROJECT_ROOT", tmp_path)

    flow._save_performance_mode_evidence(frame, "before")

    evidence = list(
        (tmp_path / "debug").glob("cooperative-performance-mode-*-before.png")
    )
    assert len(evidence) == 1
    assert cv2.imread(str(evidence[0])) is not None


def test_manual_song_choice_observes_until_player_confirms(monkeypatch, capsys):
    flow = _bare_flow()
    flow.settings = {"song_choice": "manual"}
    flow.song_choice_pause_pending = True
    now = [0.0]
    monkeypatch.setattr(cooperative_action.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(cooperative_action.time, "sleep", lambda seconds: now.__setitem__(0, now[0] + seconds))
    flow.wait_for = lambda *_args, **_kw: ("ready_button" if now[0] >= 25 else "song_unspecified", None)
    flow.click = lambda _point: pytest.fail("manual choice must never select or confirm")
    flow.pause_for_song_filter = lambda: pytest.fail("manual choice must not use automatic 10-second pause")
    flow.wait_for_preparation()
    assert 25 <= now[0] < 25.2
    assert not flow.song_choice_pause_pending
    assert capsys.readouterr().out.count("等待玩家手动选歌并确认") == 1


def test_manual_song_choice_automatic_ready_starts_observation_without_jump(monkeypatch):
    flow = _bare_flow()
    flow.settings = {"song_choice": "manual"}
    now = [0.0]
    monkeypatch.setattr(cooperative_action.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(cooperative_action.time, "sleep", lambda seconds: now.__setitem__(0, now[0] + seconds))
    flow.wait_for = lambda *_args, **_kw: ("song_unspecified", None)
    flow.click = lambda _point: pytest.fail("manual timeout must not click")
    flow.jump_after_startup_failure = lambda _reason: pytest.fail("manual timeout must not switch background")
    flow.wait_for_preparation()
    assert 60 <= now[0] < 60.2
    assert flow._automatic_start_transition.reason == "countdown-expired"


@pytest.mark.parametrize("event", ["stop", "member_exit"])
def test_manual_song_choice_preserves_stop_and_member_exit(monkeypatch, event):
    flow = _bare_flow()
    flow.settings = {"song_choice": "manual"}
    now = [0.0]
    monkeypatch.setattr(cooperative_action.time, "monotonic", lambda: now[0])
    def sleep(seconds):
        now[0] += seconds
        if event == "stop":
            flow.context.tasker.stopping = True
    monkeypatch.setattr(cooperative_action.time, "sleep", sleep)
    def wait(*_args, **_kw):
        if now[0] and event == "member_exit":
            raise MemberExited("member exited")
        return "song_unspecified", None
    flow.wait_for = wait
    flow.click = lambda _point: pytest.fail("manual observation must not click")
    with pytest.raises(InterruptedError if event == "stop" else MemberExited):
        flow.wait_for_preparation()
    assert now[0] == 0.1


def test_manual_song_choice_interface_preserves_unspecified_default():
    interface = load(ROOT / "interface.json")
    option = interface["option"]["CooperativeSongChoice"]
    assert option["default_case"] == "Unspecified"
    manual = next(case for case in option["cases"] if case["name"] == "Manual")
    pipeline = load(ROOT / "resource/pipeline/cooperative_live.json")
    params = dict(pipeline["CooperativeSongChoiceConfigure"]["custom_action_param"])
    params.update(manual["pipeline_override"]["CooperativeSongChoiceConfigure"]["custom_action_param"])
    assert params == {"song_choice": "manual"}
    assert DEFAULT_SETTINGS["song_choice"] == "unspecified"


def test_room_entry_recovers_stalled_match_popup(monkeypatch):
    """「匹配中」弹窗长时间不消失：取消 → 重新确定，而不是等到超时。"""
    clock = [0.0]
    flow = _bare_flow()
    flow.room_recovery_trial = False
    flow.capture = lambda: room_frame(90)
    flow.settings["room_tier"] = "free"
    flow.context.tasker.controller = object()
    monkeypatch.setattr(cooperative_action, "require_game_foreground", lambda _c: None)
    state = {"popup": True, "lobby": False}

    def visible(_image, name, *args):
        if name == "room_match_wait":
            return state["popup"]
        if name == "room_search":
            return not state["lobby"]
        if name == "room_wait":
            return state["lobby"]
        return False

    flow.visible = visible
    clicks = []

    def click(point):
        clicks.append((round(clock[0], 2), point))
        if point == cooperative_action.ROOM_MATCH_CANCEL_POINT:
            state["popup"] = False
        elif point == cooperative_action.ROOM_CONFIRM_POINT:
            state["popup"] = False
            state["lobby"] = True

    flow.click = click
    flow.context.run_task = lambda node, override: (
        click(tuple(override[node]["target"][:2]))
        or SimpleNamespace(status=SimpleNamespace(succeeded=True))
    )
    monkeypatch.setattr(cooperative_action.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        cooperative_action.time,
        "sleep",
        lambda seconds: clock.__setitem__(0, clock[0] + seconds),
    )

    flow.verify_room_entry(
        "entry timeout", confirm_point=cooperative_action.ROOM_CONFIRM_POINT
    )

    assert [point for _, point in clicks] == [
        cooperative_action.ROOM_MATCH_CANCEL_POINT,
        cooperative_action.ROOM_CONFIRM_POINT,
    ]
    assert clicks[0][0] == 12.0


def test_room_entry_ignores_transient_match_popup(monkeypatch):
    """匹配弹窗在阈值内自行消失时不能误触发取消重进。"""
    clock = [0.0]
    flow = _bare_flow()
    flow.room_recovery_trial = False
    flow.capture = lambda: "frame"
    flow.visible = lambda _image, name, *args: (
        (name == "room_match_wait" and clock[0] < 5.0)
        or (name == "room_wait" and clock[0] >= 6.0)
    )
    clicks = []
    flow.click = lambda point: clicks.append(point)
    monkeypatch.setattr(cooperative_action.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        cooperative_action.time,
        "sleep",
        lambda seconds: clock.__setitem__(0, clock[0] + seconds),
    )

    flow.verify_room_entry(
        "entry timeout", confirm_point=cooperative_action.ROOM_CONFIRM_POINT
    )

    assert clicks == []


def test_room_entry_falls_back_to_android_back_when_cancel_ineffective(
    monkeypatch,
):
    """「取消」没能关掉弹窗时改用 Android BACK，再重新确定。"""
    clock = [0.0]
    flow = _bare_flow()
    flow.room_recovery_trial = False
    flow.capture = lambda: room_frame(90)
    flow.settings["room_tier"] = "free"
    monkeypatch.setattr(cooperative_action, "require_game_foreground", lambda _c: None)
    state = {"popup": True, "lobby": False}

    def visible(_image, name, *args):
        if name == "room_match_wait":
            return state["popup"]
        if name == "room_wait":
            return state["lobby"]
        if name == "room_search":
            return not state["popup"] and not state["lobby"]
        return False

    flow.visible = visible
    clicks, keys = [], []

    def click(point):
        clicks.append((round(clock[0], 2), point))
        if point == cooperative_action.ROOM_CONFIRM_POINT:
            state["popup"] = False
            state["lobby"] = True

    flow.click = click
    flow.context.run_task = lambda node, override: (
        click(tuple(override[node]["target"][:2]))
        or SimpleNamespace(status=SimpleNamespace(succeeded=True))
    )
    def back(key):
        state["popup"] = False
        return SimpleNamespace(wait=lambda: keys.append((round(clock[0], 2), key)), succeeded=True)
    flow.context.tasker.controller = SimpleNamespace(post_click_key=back)
    monkeypatch.setattr(cooperative_action.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        cooperative_action.time,
        "sleep",
        lambda seconds: clock.__setitem__(0, clock[0] + seconds),
    )

    flow.verify_room_entry(
        "entry timeout", confirm_point=cooperative_action.ROOM_CONFIRM_POINT
    )

    assert keys == [(18.0, 4)]
    assert [point for _, point in clicks] == [
        cooperative_action.ROOM_MATCH_CANCEL_POINT,
        cooperative_action.ROOM_CONFIRM_POINT,
    ]


def test_room_entry_match_stall_recovery_is_bounded(monkeypatch):
    """弹窗一直不消失时只重试固定次数，之后仍按原超时失败。"""
    clock = [0.0]
    flow = _bare_flow()
    flow.room_recovery_trial = False
    flow.capture = lambda: room_frame(90)
    flow.settings["room_tier"] = "free"
    flow.context.tasker.controller = object()
    monkeypatch.setattr(cooperative_action, "require_game_foreground", lambda _c: None)
    state = {"popup": True}

    def visible(_image, name, *args):
        return (state["popup"] if name == "room_match_wait"
                else not state["popup"] if name == "room_search" else False)

    flow.visible = visible
    clicks = []

    def click(point):
        clicks.append(point)
        if point == cooperative_action.ROOM_MATCH_CANCEL_POINT:
            state["popup"] = False
        elif point == cooperative_action.ROOM_CONFIRM_POINT:
            state["popup"] = True

    flow.click = click
    flow.context.run_task = lambda node, override: (
        click(tuple(override[node]["target"][:2]))
        or SimpleNamespace(status=SimpleNamespace(succeeded=True))
    )
    monkeypatch.setattr(cooperative_action.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        cooperative_action.time,
        "sleep",
        lambda seconds: clock.__setitem__(0, clock[0] + seconds),
    )

    with pytest.raises(RuntimeError, match="entry timeout"):
        flow.verify_room_entry(
            "entry timeout", confirm_point=cooperative_action.ROOM_CONFIRM_POINT
        )

    cancels = [
        point
        for point in clicks
        if point == cooperative_action.ROOM_MATCH_CANCEL_POINT
    ]
    assert len(cancels) == cooperative_action.ROOM_MATCH_RECOVERY_LIMIT
