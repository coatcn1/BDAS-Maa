"""Native 开演前预武装的单次交接缓存。"""

from __future__ import annotations

import hashlib
import json
import os
import random
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

from .chart_repository import (
    ChartResolution,
    LocalChartRepository,
)
from .optional_diagnostics import safe_print
from .native_feedback_ticket import DEFAULT_FEEDBACK_INITIAL_STEP_MS, validate_feedback_initial_step


DEFAULT_TTL_SECONDS = 30.0
DEFAULT_READY_TIMEOUT_SECONDS = 10.0


def _env_flag(name: str) -> bool:
    """读取 opt-in 实验开关；普通启动默认关闭。"""
    value = os.environ.get(name, "")
    return value.strip().lower() in {"1", "true", "yes", "on"}


class NativePrearmError(RuntimeError):
    """Native 准备失败，或缓存缺失、过期及身份不匹配。"""


@dataclass(frozen=True, slots=True)
class NativePrearmKey:
    run_id: str
    chart_path: str


@dataclass(slots=True)
class _PrearmEntry:
    key: NativePrearmKey
    backend: Any
    expires_at: float
    timer: Any


def _normalized_chart_path(chart_path: str | Path) -> str:
    resolved = Path(chart_path).resolve(strict=False)
    return os.path.normcase(str(resolved))


def _prearm_key(run_id: str, chart_path: str | Path) -> NativePrearmKey:
    value = str(run_id).strip()
    if not value:
        raise ValueError("run_id 不能为空")
    return NativePrearmKey(value, _normalized_chart_path(chart_path))


class NativePrearmManager:
    """线程安全的单槽、单次消费 Native 预武装缓存。"""

    def __init__(
        self,
        *,
        ttl_s: float = DEFAULT_TTL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        timer_factory: Callable[[float, Callable[[], None]], Any] = (
            threading.Timer
        ),
    ) -> None:
        if ttl_s <= 0:
            raise ValueError("ttl_s 必须大于 0")
        self._ttl_s = float(ttl_s)
        self._clock = clock
        self._timer_factory = timer_factory
        self._lock = threading.RLock()
        self._entry: _PrearmEntry | None = None

    @staticmethod
    def _stop_backend(backend: Any, reason: str) -> None:
        try:
            backend.stop()
            settle = getattr(backend, 'wait_native_cleanup', None)
            if callable(settle) and not settle(4.2):
                print('NativePrearm cleanup_warning=claim-or-helper-not-terminal reason=' + reason, flush=True)
        except Exception as exc:  # noqa: BLE001 - watchdog 不能抛出到线程边界
            print(
                "NativePrearm cleanup_failed "
                f"reason={reason} error={type(exc).__name__}: {exc}",
                flush=True,
            )

    def _expire(self, entry: _PrearmEntry) -> None:
        with self._lock:
            if self._entry is not entry:
                return
            self._entry = None
        self._stop_backend(entry.backend, "ttl-expired")
        print(
            "NativePrearm expired "
            f"run_id={entry.key.run_id} chart={entry.key.chart_path}",
            flush=True,
        )

    def prepare(
        self,
        run_id: str,
        chart_path: str | Path,
        backend: Any,
        *,
        ttl_s: float | None = None,
    ) -> NativePrearmKey:
        """缓存已 ready 的后端；同时只保留最新一个交接项。"""
        try:
            lifetime = self._ttl_s if ttl_s is None else float(ttl_s)
            if lifetime <= 0:
                raise ValueError("ttl_s 必须大于 0")
            key = _prearm_key(run_id, chart_path)
            entry: _PrearmEntry

            def expire() -> None:
                self._expire(entry)

            timer = self._timer_factory(lifetime, expire)
            if hasattr(timer, "daemon"):
                timer.daemon = True
            entry = _PrearmEntry(
                key=key,
                backend=backend,
                expires_at=self._clock() + lifetime,
                timer=timer,
            )
        except Exception:
            self._stop_backend(backend, "cache-prepare-failed")
            raise
        try:
            with self._lock:
                previous = self._entry
                self._entry = entry
                # 发布缓存和启动 watchdog 必须在同一临界区，避免消费者
                # 取走尚未启动定时器的后端，或启动失败后误停已消费后端。
                try:
                    timer.start()
                except Exception:
                    self._entry = previous
                    raise
        except Exception:
            self._stop_backend(backend, "watchdog-start-failed")
            raise
        if previous is not None:
            previous.timer.cancel()
            self._stop_backend(previous.backend, "replaced")
        print(
            "NativePrearm prepared "
            f"run_id={key.run_id} chart={key.chart_path} ttl_s={lifetime:g}",
            flush=True,
        )
        return key

    def consume(self, run_id: str, chart_path: str | Path) -> Any:
        """原子消费完全匹配的预武装后端。"""
        expected = _prearm_key(run_id, chart_path)
        cleanup: _PrearmEntry | None = None
        failure: str | None = None
        with self._lock:
            entry = self._entry
            if entry is None:
                raise NativePrearmError("Native 预武装不存在或已被消费")
            if self._clock() >= entry.expires_at:
                self._entry = None
                cleanup = entry
                failure = "Native 预武装已过期"
            elif entry.key != expected:
                self._entry = None
                cleanup = entry
                failure = (
                    "Native 预武装与当前 run_id 或谱面不匹配"
                )
            else:
                self._entry = None
                entry.timer.cancel()
                print(
                    "NativePrearm consumed "
                    f"run_id={expected.run_id} chart={expected.chart_path}",
                    flush=True,
                )
                return entry.backend
        assert cleanup is not None and failure is not None
        cleanup.timer.cancel()
        self._stop_backend(cleanup.backend, "consume-rejected")
        raise NativePrearmError(failure)

    def discard(self, reason: str = "discarded") -> bool:
        """清理未消费后端；已消费后端不再归 manager 所有。"""
        with self._lock:
            entry = self._entry
            self._entry = None
        if entry is None:
            return False
        entry.timer.cancel()
        self._stop_backend(entry.backend, reason)
        return True


_GLOBAL_MANAGER = NativePrearmManager()


def _cooperative_jittered_chart(
    chart_path: Path,
    run_id: str,
    root: Path,
) -> Path:
    """协力模式按 run_id 确定性漏掉 1~2 个普通单点，避免整局全 P。

    首音是 photogate 的时钟锚点，漏掉首音会破坏整局节奏，因此漏键固定
    放在整曲末尾的最后 1~2 个单点，中段节奏不受影响。漏 1 个还是 2 个
    由 run_id 决定，同一次 run 内两次解析结果一致，保证预武装与正式
    消费拿到同一份谱面。
    """
    try:
        payload = json.loads(Path(chart_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return Path(chart_path)
    chart = payload.get("chart")
    if not isinstance(chart, list):
        return Path(chart_path)
    singles = [
        index
        for index, entry in enumerate(chart)
        if isinstance(entry, dict) and entry.get("type") == "Single"
    ]
    candidates = singles[1:]
    if not candidates:
        return Path(chart_path)
    rng = random.Random(hashlib.sha1(run_id.encode("utf-8")).digest())
    drops = min(len(candidates), rng.randint(1, 2))
    # 从全部单点的末尾取最后 1~2 个；candidates 已排除首音，因此
    # 首音不会被删除，删除下标降序保证原列表删除安全。
    dropped = sorted(candidates[-drops:], reverse=True)
    jittered = json.loads(json.dumps(payload, ensure_ascii=False))
    for index in dropped:
        del jittered["chart"][index]
    output_dir = root / "debug" / "jittered-charts"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{run_id}.json"
    output_path.write_text(
        json.dumps(jittered, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"NativeCooperativeJitter run_id={run_id} dropped={drops} "
        f"singles={len(singles)}",
        flush=True,
    )
    return output_path


def resolve_confirmed_chart(
    live_run: Any,
    difficulty: str,
    *,
    repository: LocalChartRepository | None = None,
    project_root: str | Path | None = None,
) -> ChartResolution:
    """只接受本轮准备页已确认的歌曲与难度。"""
    if live_run is None or not bool(live_run.prepared_for_play):
        return ChartResolution(None, "no fresh song/difficulty identity")
    if str(live_run.difficulty).strip().lower() != str(difficulty).strip().lower():
        return ChartResolution(None, "no fresh song/difficulty identity")
    root = (
        Path(project_root)
        if project_root is not None
        else Path(__file__).resolve().parents[2]
    )
    repository = repository or LocalChartRepository(root / "resource" / "charts")
    resolution = repository.resolve(
        live_run.song_id,
        difficulty,
        level=getattr(live_run, "song_level", None),
        title=getattr(live_run, "song_title", None),
    )
    selection = resolution.selection
    mode = str(getattr(live_run, "mode", "") or "").lower()
    # 协力与竞演都是多人演出：按 run 生成确定性的漏键副本，避免整局全 P。
    if selection is not None and mode in ("cooperative", "versus"):
        from .profile_store import RealtimeProfileStore

        runtime_options = RealtimeProfileStore(
            root / "profiles"
        ).runtime_options()
        from .native_random_great import random_great_enabled
        runtime_options = frozen_native_runtime_options(live_run, runtime_options)
        random_great = (bool(runtime_options.get("native_realtime_enabled", False))
                        and random_great_enabled(runtime_options, mode))
        # 双开时保留 canonical，待 GREAT 按完整原谱校验后在后端内存中漏键。
        if bool(runtime_options.get("cooperative_jitter_enabled", True)) and not random_great:
            jittered_path = _cooperative_jittered_chart(
                selection.path,
                str(getattr(live_run, "run_id", "")),
                root,
            )
            if jittered_path != selection.path:
                selection = replace(selection, path=jittered_path)
                resolution = ChartResolution(selection, resolution.reason)
    return resolution


def controller_adb_endpoint(controller: Any) -> tuple[str, str]:
    """从 Maa controller 取真实 ADB 端点，缺失时禁止猜测。"""
    try:
        info = dict(controller.info or {})
    except Exception as exc:
        raise RuntimeError(
            "Native 需要 controller.info 中的 adb_path 和 adb_serial"
        ) from exc
    adb_path = str(info.get("adb_path") or "").strip()
    adb_serial = str(info.get("adb_serial") or "").strip()
    if not adb_path or not adb_serial:
        raise RuntimeError(
            "Native 需要 controller.info 中的 adb_path 和 adb_serial"
        )
    return adb_path, adb_serial


def frozen_native_runtime_options(live_run, runtime_options):
    runtime_options = dict(runtime_options)
    runtime_options.pop("native_early_start_enabled", None)
    if live_run is None:
        return dict(runtime_options)
    from .live_session import current_live_run, update_live_run
    current = current_live_run()
    if current is not None and current.run_id == live_run.run_id:
        live_run = current
    snapshot = getattr(live_run, "native_runtime_options", None)
    if snapshot is not None:
        snapshot = dict(snapshot)
        snapshot.pop("native_early_start_enabled", None)
        return runtime_options | snapshot
    snapshot = {key: bool(runtime_options.get(key, False)) for key in (
        "native_realtime_enabled", "native_life_feedback_enabled", "native_wait_jitter_filter_enabled")}
    snapshot["native_life_feedback_initial_step_ms"] = validate_feedback_initial_step(
        runtime_options.get("native_life_feedback_initial_step_ms", DEFAULT_FEEDBACK_INITIAL_STEP_MS))
    snapshot["cooperative_jitter_enabled"] = bool(runtime_options.get("cooperative_jitter_enabled", True))
    from .native_random_great import validate_random_great_options
    snapshot.update(validate_random_great_options(runtime_options))
    if current is not None and current.run_id == live_run.run_id:
        update_live_run(native_runtime_options=dict(snapshot))
    return dict(runtime_options) | snapshot


def prepare_native_for_settings_gate(
    *,
    controller: Any,
    live_run: Any,
    difficulty: str,
    project_root: str | Path,
    runtime_options: dict[str, Any] | None = None,
    repository: LocalChartRepository | None = None,
    backend_factory: Callable[..., Any] | None = None,
    manager: NativePrearmManager = _GLOBAL_MANAGER,
    ready_timeout_s: float = DEFAULT_READY_TIMEOUT_SECONDS,
    ttl_s: float = DEFAULT_TTL_SECONDS,
    wait_observer=None,
    should_stop=None,
) -> Any | None:
    """在 SettingsGate 成功后编译、武装并缓存 Native 后端。"""
    root = Path(project_root)
    if runtime_options is None:
        from .profile_store import RealtimeProfileStore

        runtime_options = RealtimeProfileStore(
            root / "profiles"
        ).runtime_options()
    runtime_options = frozen_native_runtime_options(live_run, runtime_options)
    if not bool(runtime_options.get("native_realtime_enabled", False)):
        return None

    manager.discard("new-prearm-attempt")
    resolution = resolve_confirmed_chart(
        live_run,
        difficulty,
        repository=repository,
        project_root=root,
    )
    selection = resolution.selection
    if selection is None:
        # Easy/Normal 未收录本地谱面，或身份/等级冲突时没有可靠谱面；
        # 本局必须整体回退 Legacy 视觉演奏，不能在预武装阶段把任务打停。
        print(
            "NativePrearm skipped=true reason=no-reliable-local-chart "
            f"detail={resolution.reason}",
            flush=True,
        )
        return None
    adb_path, adb_serial = controller_adb_endpoint(controller)
    if backend_factory is None:
        from .native_play import NativeMinitouchBackend

        backend_factory = NativeMinitouchBackend
    # 单人正式局复用已冻结的反馈选项；两条依赖同时交给同一预武装后端，
    # 避免正式启动时再读环境而切换模型。其他模式保留原显式试验入口。
    solo_feedback_options = {}
    if (str(getattr(live_run, "mode", "")) == "formal"
            and bool(runtime_options.get("native_life_feedback_enabled", False))):
        solo_feedback_options = {
            "observation_clock_trial_enabled": True,
            "visual_refresh_enabled": True,
        }
    backend_options = dict(
        adb_path=adb_path,
        serial=adb_serial,
        # y=565 是视觉预判线；Native 直触必须与 Legacy/上游一致落在 y=590。
        judgement_y=590,
        press_bias_ms=0,
        start_gate_mode=str(
            getattr(live_run, "mode", None) or "realtime"
        ),
        run_id=live_run.run_id,
        jlog_path=(
            root / "debug" / "native-jlog" / f"{live_run.run_id}.jsonl"
        ),
        drift_rate_correction_enabled=_env_flag(
            "MAABANGDREAM_NATIVE_DRIFT_RATE_CORRECTION"
        ),
        wait_jitter_trial_enabled=bool(runtime_options.get("native_wait_jitter_filter_enabled", False)),
        random_great_options=runtime_options,
        life_feedback_initial_step_ms=runtime_options.get(
            "native_life_feedback_initial_step_ms", DEFAULT_FEEDBACK_INITIAL_STEP_MS),
        chart_level=getattr(selection, "level", None),
        expected_notes=getattr(selection, "expected_notes", None),
        # 仅双开路径使用内存漏键；只漏键时已选中旧谱面副本，不可重复删除。
        cooperative_jitter_enabled=(bool(runtime_options.get("cooperative_jitter_enabled", True))
                                    and bool(runtime_options.get("native_random_great_enabled", False))
                                    and str(getattr(live_run, "mode", "")) in {"cooperative", "versus"}),
        life_feedback_enabled=(bool(runtime_options.get("native_life_feedback_enabled", False))
                               and str(getattr(live_run, "mode", "")) in {
                                   "formal", "challenge", "cooperative", "versus", "continuous", "medley"}),
        **solo_feedback_options,
    )
    backend = None
    backend_stopped = False
    try:
        backend = backend_factory(selection.path, **backend_options)
        ready_deadline = time.monotonic() + float(ready_timeout_s)
        backend.arm()
        ready_kwargs = {} if wait_observer is None and should_stop is None else {
            "wait_observer": wait_observer, "should_stop": should_stop}
        if not bool(backend.wait_until_ready(float(ready_timeout_s), **ready_kwargs)):
            raise RuntimeError("Native 预武装等待 minitouch ready 失败")
        if should_stop is not None and should_stop():
            raise InterruptedError("用户已停止任务")
        capacity_required = getattr(backend, "random_great_requires_contact_capacity", lambda: False)()
        capacity = getattr(backend, "random_great_contact_capacity", lambda: None)() if capacity_required else 10
        if capacity_required and capacity != 10:
            safe_print(f"NativeRandomGreat fallback=device-contact-capacity-unverified capacity={capacity}", flush=True)
            # 构造时尚无握手容量；原对象完整清理后才可创建一次独立回退对象。
            backend_stopped = True
            backend.stop()
            settle = getattr(backend, "wait_native_cleanup", None)
            settled = callable(settle) and settle(4.2)
            release = backend.report()
            if (not settled or release.get("release_confirmed") is not True
                    or release.get("release_sequence_confirmed") is not True or release.get("release_error")):
                raise RuntimeError("随机 GREAT 容量回退前无法确认本轮触点完整释放")
            if should_stop is not None and should_stop():
                raise InterruptedError("用户已停止任务")
            remaining = ready_deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError("随机 GREAT 容量回退已耗尽预武装总等待预算")
            fallback_options = dict(backend_options)
            fallback_options["random_great_options"] = dict(runtime_options, native_random_great_enabled=False)
            fallback_options["random_great_fallback_reason"] = "device-contact-capacity-unverified"
            backend = backend_factory(selection.path, **fallback_options)
            backend_stopped = False
            backend.arm()
            remaining = ready_deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError("随机 GREAT 容量回退已耗尽预武装总等待预算")
            if not bool(backend.wait_until_ready(remaining, **ready_kwargs)):
                raise RuntimeError("随机 GREAT 容量回退后 Native 等待 ready 失败")
            if should_stop is not None and should_stop():
                raise InterruptedError("用户已停止任务")
    except Exception as exc:
        if backend is not None and not backend_stopped:
            NativePrearmManager._stop_backend(backend, "prepare-failed")
        if isinstance(exc, InterruptedError):
            raise
        raise NativePrearmError(
            "Native 预武装失败："
            f"{type(exc).__name__}: {exc}"
        ) from exc
    manager.prepare(
        live_run.run_id,
        selection.path,
        backend,
        ttl_s=float(ttl_s),
    )
    return selection


def consume_prearmed_backend(run_id: str, chart_path: str | Path) -> Any:
    return _GLOBAL_MANAGER.consume(run_id, chart_path)


def discard_prearmed_backend(reason: str = "discarded") -> bool:
    return _GLOBAL_MANAGER.discard(reason)
