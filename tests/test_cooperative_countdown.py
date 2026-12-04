from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest
import cv2

from agent.realtime import cooperative_action as module
from agent.realtime.cooperative_action import CooperativeLiveFlow, MemberExited, RoomPreparationTimeout
from agent.realtime.final_cover import FinalCoverStartupFailure
from agent.realtime.live_session import current_live_run, reset_live_run, update_live_run


def cooperative_preparation_frame():
    image = np.full((720, 1280, 3), 245, dtype=np.uint8)
    for x in (105, 320):
        image[110:320, x + 10:x + 195] = (200, 80, 40)
    for name, point in module.COOPERATIVE_DIFFICULTY_TARGETS.items():
        if name == "Special":
            continue
        color = (40, 40, 200) if name == "Expert" else (145, 145, 145)
        cv2.circle(image, point, 29, color, -1, cv2.LINE_AA)
        cv2.circle(image, point, 29, (80, 80, 80), 2, cv2.LINE_AA)
    return image


@pytest.fixture
def countdown_flow(monkeypatch):
    now = [0.0]
    images = {name: np.full((720, 1280, 3), value, dtype=np.uint8)
              for name, value in (("song_unspecified", 100), ("ready_button", 101),
                                  ("unknown", 102), ("cover", 103), ("member_exit_title", 104))}
    images["black"] = np.zeros((720, 1280, 3), dtype=np.uint8)
    state = {id(image): name for name, image in images.items()}
    flow = object.__new__(CooperativeLiveFlow)
    flow.context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    flow.settings = {"song_choice": "manual", "difficulty": "Expert", "debug_recording": False,
                     "cooperative_member_loading_guard_enabled": True}
    flow.capture = lambda: images["song_unspecified"]
    flow.visible = lambda image, name, *_: state[id(image)] == name
    flow.click = lambda _: pytest.fail("自动准备观察不能发送点击")
    flow.play = lambda: pytest.fail("缺少实际难度及 Profile 时不能启动输入")
    flow.playfield_entry_evidence = SimpleNamespace(reset=lambda: None)
    flow._start_startup_diagnostics = lambda: None
    monkeypatch.setattr(module, "check_preplay_connection_failed", lambda *_: None)
    monkeypatch.setattr(module.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(module.time, "sleep", lambda seconds: now.__setitem__(0, now[0] + seconds))
    resolution = SimpleNamespace(confirmation=SimpleNamespace(song_id="current-cover"))
    calls = []

    def resolver():
        consecutive = [0]

        def observe(image):
            calls.append((now[0], state[id(image)]))
            consecutive[0] = consecutive[0] + 1 if image is images["cover"] else 0
            return resolution if consecutive[0] >= 2 else None

        return SimpleNamespace(observe=observe)

    flow.make_final_cover_entry_resolver = resolver
    reset_live_run(mode="cooperative", difficulty="Expert", prepared_for_play=False)
    return flow, now, images, calls


def test_confirmed_song_page_deadline_survives_unrecognised_frames(countdown_flow):
    flow, now, images, _ = countdown_flow
    flow.capture = lambda: images["song_unspecified"] if now[0] < 1 else images["unknown"]

    flow.wait_for_preparation()

    assert flow._song_choice_observed_at == 0
    assert 60 <= now[0] < 60.4
    assert flow._automatic_start_transition.reason == "countdown-expired"


def test_ready_page_has_thirty_second_deadline(countdown_flow):
    flow, now, images, _ = countdown_flow
    flow.capture = lambda: images["ready_button"] if now[0] < 1 else images["unknown"]
    flow.wait_for_preparation()
    assert flow._automatic_preparation_deadline == 30
    now[0] = 1
    flow.capture = lambda: images["cover"] if now[0] >= 30 else images["unknown"]

    with pytest.raises(FinalCoverStartupFailure, match="实际难度"):
        flow.prepare()

    assert 30 <= now[0] < 30.4


def test_early_black_hands_same_frame_to_cover_observation_without_input(countdown_flow):
    flow, now, images, calls = countdown_flow
    flow.capture = lambda: (images["song_unspecified"] if now[0] < 1 else
                            images["black"] if 12 <= now[0] < 13 else
                            images["cover"] if now[0] >= 13 else images["unknown"])
    flow.wait_for_preparation()
    assert 12 <= now[0] < 12.4
    assert flow._automatic_start_transition.image is images["black"]

    with pytest.raises(FinalCoverStartupFailure, match="未启动演奏输入"):
        flow.prepare()

    assert now[0] < 13.5
    assert current_live_run().startup_final_cover_image is None
    assert len([entry for entry in calls if entry[1] == "cover"]) == 2


def test_stable_unverified_cover_is_observed_once_per_capture_without_startup_credentials(countdown_flow):
    flow, now, images, calls = countdown_flow
    flow.capture = lambda: images["song_unspecified"] if now[0] < 1 else images["cover"]
    flow.wait_for_preparation()
    assert [name for _, name in calls] == ["cover", "cover"]
    assert flow._automatic_start_transition.reason == "final-cover-unverified"
    flow.capture = lambda: pytest.fail("已确认封面必须沿用同帧证据")

    with pytest.raises(FinalCoverStartupFailure, match="实际难度"):
        flow.prepare()

    assert current_live_run().startup_final_cover_resolution is None


def test_unconfirmed_room_keeps_original_bounded_wait(countdown_flow):
    flow, now, images, _ = countdown_flow
    flow.capture = lambda: images["unknown"]
    with pytest.raises(RoomPreparationTimeout, match="180秒"):
        flow.wait_for_preparation()
    assert 180 <= now[0] < 181
    assert getattr(flow, "_automatic_preparation_deadline", None) is None


@pytest.mark.parametrize("black_visible", [True, False])
def test_default_flow_observes_cover_without_song_or_ready_markers(countdown_flow, monkeypatch, black_visible):
    monkeypatch.delenv("MAABANGDREAM_COOPERATIVE_EARLY_COVER", raising=False)
    flow, now, images, _ = countdown_flow
    production_flow = CooperativeLiveFlow(flow.context, flow.settings)
    production_flow.__dict__.update(flow.__dict__)
    flow = production_flow
    flow._room_observation_confirmed = True
    flow.capture = lambda: (images["cover"] if now[0] >= 1.4 else
                            images["black"] if black_visible and now[0] >= 1 else images["unknown"])

    flow.wait_for_preparation()

    assert now[0] < 2
    assert flow._automatic_start_transition.reason == ("black-transition" if black_visible else "final-cover-unverified")
    assert getattr(flow, "_automatic_preparation_deadline", None) is None
    with pytest.raises(FinalCoverStartupFailure, match="实际难度"):
        flow.prepare()
    assert current_live_run().startup_final_cover_resolution is None


def test_early_cover_candidate_requires_confirmed_current_room(countdown_flow):
    flow, now, images, calls = countdown_flow
    flow.capture = lambda: images["cover"]
    with pytest.raises(RoomPreparationTimeout):
        flow.wait_for_preparation()
    assert now[0] >= 180
    assert calls == []


def test_room_wait_confirms_passive_observation_without_starting_countdown(countdown_flow):
    flow, now, images, _ = countdown_flow
    flow.visible = lambda image, name, *_: (
        name == "room_wait" and image is images["unknown"]
    )
    flow.capture = lambda: images["unknown"] if now[0] < 0.5 else images["black"]
    flow.wait_for_preparation()
    assert now[0] < 1
    assert flow._room_observation_confirmed
    assert getattr(flow, "_automatic_preparation_deadline", None) is None


def test_cached_cover_and_its_copy_do_not_accumulate_stability(countdown_flow):
    flow, _, images, calls = countdown_flow
    flow._room_observation_confirmed = True
    flow._preparation_gates_complete = True
    flow._last_capture_timestamp = 0
    assert flow._observe_preparation_cover(images["cover"]) is None
    flow.visible = lambda *_: False
    assert flow._observe_preparation_cover(images["cover"].copy()) is None
    assert len(calls) == 1
    flow._last_capture_timestamp = 0.1
    assert flow._observe_preparation_cover(images["cover"]) == "final-cover"
    assert len(calls) == 2


def test_cover_stability_is_reset_on_new_run_and_known_lobby(countdown_flow):
    flow, now, images, calls = countdown_flow
    flow._room_observation_confirmed = True
    flow._preparation_gates_complete = True
    assert flow._observe_preparation_cover(images["cover"]) is None
    reset_live_run(mode="cooperative", difficulty="Expert", prepared_for_play=False)
    now[0] += 0.1
    assert flow._observe_preparation_cover(images["cover"]) is None
    flow._observe_preparation_countdown("room-wait", images["unknown"])
    now[0] += 0.1
    assert flow._observe_preparation_cover(images["cover"]) is None
    now[0] += 0.1
    assert flow._observe_preparation_cover(images["cover"]) == "final-cover"
    assert len(calls) == 4


@pytest.mark.parametrize("event", ["stop", "member-exit"])
def test_early_observation_prioritises_stop_and_member_exit_without_markers(countdown_flow, event):
    flow, now, images, _ = countdown_flow
    flow._room_observation_confirmed = True

    def capture():
        if now[0] >= 0.5:
            if event == "stop":
                flow.context.tasker.stopping = True
                raise InterruptedError("用户已停止任务")
            return images["member_exit_title"]
        return images["unknown"]

    flow.capture = capture
    with pytest.raises(InterruptedError if event == "stop" else MemberExited):
        flow.wait_for_preparation()
    assert now[0] < 1


def test_loading_occlusion_waits_for_ready_button_and_never_confirms_absence(countdown_flow):
    flow, now, images, _ = countdown_flow
    flow._room_observation_confirmed = True
    flow._preparation_gates_complete = True
    flow._automatic_preparation_deadline = 30
    flow.template_box = lambda image, *_: ((1000, 600, 100, 50) if image is images["ready_button"] else None)
    flow._preparation_page_difficulty = lambda image: "Expert" if image is images["unknown"] else None
    flow.capture = lambda: images["unknown"] if now[0] < 0.5 else images["ready_button"]
    clicks = []
    flow.click = clicks.append
    flow.watch_ready_delivery_after_click = lambda: "black"

    assert flow.ready_up_and_verify(initial_image=images["unknown"]) == "black"
    assert 0.5 <= now[0] < 0.7
    assert clicks == [(1050, 625)]


def test_loading_without_transition_never_confirms_ready_or_dispatches_input(countdown_flow):
    flow, now, images, _ = countdown_flow
    flow._room_observation_confirmed = True
    flow._automatic_preparation_deadline = 0.5
    flow._preparation_page_difficulty = lambda _: "Expert"
    flow.template_box = lambda *_: None
    flow.capture = lambda: images["unknown"]
    with pytest.raises(module._AutomaticPreparationTransition) as failure:
        flow.ready_up_and_verify(initial_image=images["unknown"])
    assert failure.value.reason == "countdown-expired"
    assert 0.5 <= now[0] < 0.7
    assert current_live_run().startup_final_cover_resolution is None


def test_delivery_reports_unknown_receipt_when_button_is_occluded(countdown_flow):
    flow, _, images, _ = countdown_flow
    flow._room_observation_confirmed = True
    flow._preparation_page_difficulty = lambda _: "Expert"
    flow.template_box = lambda *_: None
    flow.capture = lambda: images["unknown"]
    assert flow.watch_ready_delivery_after_click(timeout=0.2) == "receipt-unknown"


def test_independent_preparation_layout_requires_circles_and_member_cards():
    flow = object.__new__(CooperativeLiveFlow)
    image = cooperative_preparation_frame()
    assert flow._preparation_page_difficulty(image) == "Expert"
    without_members = image.copy()
    without_members[:530] = 245
    assert flow._preparation_page_difficulty(without_members) is None
    without_circles = image.copy()
    without_circles[530:] = 245
    assert flow._preparation_page_difficulty(without_circles) is None


@pytest.mark.parametrize("profile_matches", [True, False])
def test_real_readonly_difficulty_and_profile_gate_share_current_run(
    countdown_flow, monkeypatch, capsys, profile_matches,
):
    from agent.realtime import difficulty_action, performance_settings_action
    from agent.realtime.chart_repository import ChartResolution

    flow, _, _, _ = countdown_flow
    flow._room_observation_confirmed = True
    image = cooperative_preparation_frame()
    flow.visible = lambda *_: False
    captures = []
    flow.capture = lambda: (captures.append(True), image)[1]
    flow.context.tasker.controller = SimpleNamespace(
        post_click=lambda *_: pytest.fail("只读准备页禁止难度输入"),
        post_screencap=lambda: pytest.fail("必须复用协力截图入口"),
    )
    flow.ready_up_and_verify = lambda **_: "black"
    flow.ensure_performance_mode_off = lambda *, initial_image: initial_image
    monkeypatch.setattr(difficulty_action, "read_song_level", lambda *_: 26)
    monkeypatch.setattr(difficulty_action, "recognize_song_title", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(difficulty_action, "resolve_chart_for_selected_song",
                        lambda *_: ChartResolution(None, "missing chart candidate"))
    monkeypatch.setattr(performance_settings_action.RealtimeProfileStore, "runtime_options",
                        lambda _: {"note_speed_settings_enabled": False, "native_realtime_enabled": False})
    lookups = []

    def resolve_profile(_store, *, difficulty, current_signature):
        lookups.append((difficulty, current_signature))
        if not profile_matches:
            raise ValueError("Profile 环境签名不符")
        return SimpleNamespace(note_speed=5.0, profile_path=Path("expert.json"))

    monkeypatch.setattr(performance_settings_action.RealtimeProfileStore,
                        "resolve_latest_for_environment", resolve_profile)
    monkeypatch.setattr(performance_settings_action, "discard_prearmed_backend", lambda *_: None)
    monkeypatch.setattr(performance_settings_action, "write_preflight_terminal_result", lambda **_: None)
    performance_settings_action.clear_verified_settings()
    run_id = current_live_run().run_id
    flow.wait_for_preparation()
    if profile_matches:
        flow.prepare()
        assert flow._preparation_gates_complete
        assert performance_settings_action.verified_settings("Expert", clock=lambda: 0).profile == "expert.json"
    else:
        with pytest.raises(ValueError, match="Profile 环境签名不符"):
            flow.prepare()
        assert not getattr(flow, "_preparation_gates_complete", False)
        output = capsys.readouterr().out
        assert "final_cover=not-observed" in output
        assert "actual_difficulty_verified=true" in output
        assert "profile_gate=failed" in output
    assert current_live_run().run_id == run_id
    assert current_live_run().prepared_for_play
    assert current_live_run().difficulty == "Expert"
    assert current_live_run().song_level == 26
    assert current_live_run().startup_final_cover_resolution is None
    assert [difficulty for difficulty, _ in lookups] == ["Expert"]
    assert len(captures) == 3
    performance_settings_action.clear_verified_settings()


@pytest.mark.parametrize("stage", ["difficulty", "profile"])
def test_internal_wrappers_preserve_room_recovery_exception(countdown_flow, stage):
    flow, _, images, _ = countdown_flow
    flow.context.tasker.controller = SimpleNamespace()
    failure = module.RoomEntryTransient("连接失败待恢复")

    def capture():
        raise failure

    argv = flow.action_argv({"difficulty": "Expert", "mode": "cooperative"})
    with pytest.raises(module.RoomEntryTransient) as caught:
        if stage == "difficulty":
            module.RealtimeDifficultySelect().run_for_cooperative(
                flow.context, argv, capture=capture, can_select=lambda _: False,
                initial_image=None, wait_for_button=lambda image: image,
                transition_errors=(module.RoomEntryTransient,),
            )
        else:
            module.RealtimePerformanceSettingsGate().run_for_cooperative(
                flow.context, argv, capture=capture,
                transition_errors=(module.RoomEntryTransient,),
            )
    assert caught.value is failure


def test_dark_frame_followed_by_preparation_restores_member_exit_window(countdown_flow):
    flow, now, images, _ = countdown_flow
    flow._room_observation_confirmed = True
    flow._preparation_page_difficulty = lambda image: "Expert" if image is images["unknown"] else None
    flow.dismiss_member_exit = lambda: None
    frames = iter([images["black"], images["unknown"], images["member_exit_title"]])
    flow.capture = lambda: next(frames)
    with pytest.raises(MemberExited):
        flow.watch_member_exit_before_black(timeout=1, continue_after_black=True)
    assert now[0] < 0.5


def test_readonly_wrong_difficulty_waits_for_button_or_transition(countdown_flow):
    flow, _, _, _ = countdown_flow
    flow.context.tasker.controller = SimpleNamespace()
    image = cooperative_preparation_frame()
    waited = []
    transition = module._AutomaticPreparationTransition(image, "black-transition")

    def wait_for_button(frame):
        waited.append(frame)
        raise transition

    with pytest.raises(module._AutomaticPreparationTransition) as caught:
        module.RealtimeDifficultySelect().run_for_cooperative(
            flow.context,
            flow.action_argv({"difficulty": "Special", "mode": "cooperative",
                             "difficulty_targets": module.COOPERATIVE_DIFFICULTY_TARGETS}),
            capture=lambda: pytest.fail("首帧应复用"), can_select=lambda _: False,
            initial_image=image, wait_for_button=wait_for_button,
            transition_errors=(module._AutomaticPreparationTransition,),
        )
    assert caught.value is transition
    assert waited == [image]


@pytest.mark.parametrize("event", ["stop", "member-exit"])
def test_automatic_wait_prioritises_stop_and_member_exit(countdown_flow, event):
    flow, now, images, _ = countdown_flow

    def capture():
        if now[0] >= 5:
            if event == "stop":
                flow.context.tasker.stopping = True
                raise InterruptedError("用户已停止任务")
            return images["member_exit_title"]
        return images["song_unspecified"] if now[0] < 1 else images["unknown"]

    flow.capture = capture
    with pytest.raises(InterruptedError if event == "stop" else MemberExited):
        flow.wait_for_preparation()
    assert now[0] < 6


def test_verified_preparation_can_reuse_confirmed_automatic_cover(countdown_flow):
    flow, _, images, _ = countdown_flow
    resolution = SimpleNamespace(confirmation=SimpleNamespace(song_id="current-cover"))
    update_live_run(startup_final_cover_image=images["cover"], startup_final_cover_resolution=resolution)
    flow._automatic_start_transition = module._AutomaticPreparationTransition(images["cover"], "final-cover")
    flow._preparation_gates_complete = True
    flow.capture = lambda: pytest.fail("稳定封面不能再采样")
    flow.prepare()
    assert current_live_run().startup_final_cover_resolution is resolution


def test_temporary_ready_marker_loss_resumes_verified_page(countdown_flow):
    flow, now, images, _ = countdown_flow
    flow._observe_preparation_countdown("ready_button", None)
    flow.capture = lambda: images["ready_button"] if now[0] >= 0.5 else images["unknown"]

    restored = flow._wait_for_automatic_start(images["unknown"])

    assert restored is images["ready_button"]
    assert 0.5 <= now[0] < 0.7
    assert flow._automatic_preparation_deadline == 30


def test_confirmed_current_song_hands_early_black_out_of_selection_loop(countdown_flow):
    flow, now, images, _ = countdown_flow
    flow.settings["song_choice"] = "current"
    flow.song_choice_pause_pending = False
    confirms = []

    def confirm(point):
        confirms.append(point)
        return True

    flow.guarded_song_choice_click = confirm
    flow.capture = lambda: images["black"] if confirms else images["song_unspecified"]
    flow.wait_for_preparation()

    assert confirms == [module.COOPERATIVE_SONG_CONFIRM_POINT]
    assert flow._automatic_start_transition.reason == "black-transition"
    assert flow._automatic_start_transition.image is images["black"]
    assert now[0] < 1


@pytest.mark.parametrize("failure", [MemberExited("退出"), RuntimeError("Profile 环境签名不符")])
def test_prepare_propagates_hard_failures_without_observation(countdown_flow, failure):
    flow, _, _, _ = countdown_flow
    flow._automatic_preparation_deadline = 30
    flow._prepare_from_page = lambda: (_ for _ in ()).throw(failure)
    flow._observe_automatic_start = lambda *_: pytest.fail("硬失败不能改写为自动准备")
    with pytest.raises(type(failure), match=str(failure)):
        flow.prepare()
