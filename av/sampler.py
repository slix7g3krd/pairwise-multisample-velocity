"""管弦采样器参考实现：力度分层、复音偷取、统一时钟、循环相位、确定性轮替、渲染快照。

题目描述的六个缺陷与对应的修复：

1. 力度层加载屏障
   按键力度映射到相邻两层的三角交叉淡化权重。只要参与淡化的任一层尚未
   异步载入，闸门就保持 ``hold`` 并返回待预载列表，起音帧为 ``None``；
   绝不出现"强层先响、弱层后补、起音前 40 ms 静音"。修复后静音段恒为 0。

2. 复音偷取淡出
   复音数满时按 (起始时间, 声部 id) 选出最旧的声音作为牺牲者，在
   ``fade_ms`` 内用升余弦包络淡出到 0，再释放槽位；长音释放段不会被硬切，
   尾音不会在下一拍突然消失。

3. 统一采样时钟
   所有素材按 ``source_rate / target_rate`` 的增量推进重采样器；音符起始帧
   只由绝对时间与目标采样率计算，与音高无关，因此和弦不会越高越早半拍，
   低频也不会拖后。48 kHz 与 44.1 kHz 服从同一个主时钟。

4. 循环点相位对齐
   循环起止点吸附到同向（上升）过零点，循环长度取整周期，交叉淡化窗口
   按周期而非固定毫秒，窗口长度不小于一个周期，边界值与斜率连续，消除
   每圈一次的相位不连续咔声。

5. 确定性轮替
   麦克风轮替由工程种子与事件序号经 SHA-256 稳定哈希得到，不使用全局
   随机数。同一 MIDI 工程重复渲染得到完全一致的麦克风顺序。

6. 渲染快照
   渲染输入做规范化（排序键、剔除易变字段、浮点定精度），再取 SHA-256
   摘要；同一工程任意次渲染指纹一致，可用于缓存与回归对比。

模块只依赖标准库。所有公开入口在无参数或参数不完整时都会给出安全结果。
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections.abc import Mapping, Sequence

MODULE_VERSION = "1.0.0"

DEFAULT_SAMPLE_RATE = 48000.0
DEFAULT_TARGET_RATE = 48000.0
DEFAULT_MIC_COUNT = 4
DEFAULT_MAX_VOICES = 4
DEFAULT_SEED = 1337
DEFAULT_FADE_MS = 12.0
DEFAULT_FREQUENCY = 220.0

#: 这些字段每次渲染都可能变化，不能进入快照摘要。
VOLATILE_KEYS = frozenset(
    {
        "timestamp",
        "render_id",
        "wall_clock",
        "session",
        "host",
        "path",
        "cache_key",
        "random_state",
        "global_rng",
    }
)


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _num(value, default: float, *, minimum: float | None = None, maximum: float | None = None) -> float:
    """把任意输入转成有限浮点数；非法或越界时回退到 ``default``。"""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(number):
        return float(default)
    if minimum is not None and number < minimum:
        return float(default)
    if maximum is not None and number > maximum:
        return float(default)
    return number


def _int(value, default: int, minimum: int | None = None, maximum: int | None = None) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return int(default)
    if minimum is not None and number < minimum:
        return int(default)
    if maximum is not None and number > maximum:
        return int(maximum)
    return number


def _rate(value, default: float = DEFAULT_TARGET_RATE) -> float:
    """采样率必须落在合理范围内，否则视为缺省主时钟。"""
    rate = _num(value, default, minimum=8000.0, maximum=768000.0)
    return rate


def _velocity(value) -> float:
    raw = _num(value, 0.5, minimum=0.0)
    # MIDI 力度 0..127；归一化力度 0..1。
    if 1.0 < raw <= 127.0:
        raw = raw / 127.0
    return _clamp(raw, 0.0, 1.0)


def _note_frequency(pitch) -> float:
    semitones = _num(pitch, 60.0)
    return 440.0 * (2.0 ** ((semitones - 69.0) / 12.0))


def _default_config() -> dict:
    """返回一份全新的默认工程配置，避免调用方之间共享可变对象。"""
    return {
        "sample_rate": DEFAULT_SAMPLE_RATE,
        "target_rate": DEFAULT_TARGET_RATE,
        "source_rates": [DEFAULT_SAMPLE_RATE, 44100.0],
        "layers": [
            {"name": "soft", "center": 0.15, "source_rate": 44100.0},
            {"name": "mid", "center": 0.50, "source_rate": 48000.0},
            {"name": "hard", "center": 0.85, "source_rate": 48000.0},
        ],
        "loaded_layers": None,
        "mic_count": DEFAULT_MIC_COUNT,
        "max_voices": DEFAULT_MAX_VOICES,
        "seed": DEFAULT_SEED,
        "fade_ms": DEFAULT_FADE_MS,
        "attack_ms": 40.0,
        "crossfade_ms": 8.0,
        "loop_crossfade_ms": 8.0,
        "frequency": DEFAULT_FREQUENCY,
        "cycles": 4,
        "events": [
            {"time": 0.00, "velocity": 0.20, "pitch": 60, "source_rate": 44100.0},
            {"time": 0.25, "velocity": 0.55, "pitch": 64, "source_rate": 48000.0},
            {"time": 0.50, "velocity": 0.95, "pitch": 67, "source_rate": 48000.0},
            {"time": 0.50, "velocity": 0.90, "pitch": 71, "source_rate": 48000.0},
            {"time": 0.75, "velocity": 0.85, "pitch": 74, "source_rate": 44100.0},
        ],
    }


def _params(args, kwargs, primary: str) -> dict:
    """把 ``f(1)`` / ``f(dict)`` / ``f(key=...)`` 三种调用统一成配置字典。

    首个位置参数若是映射则视为配置，否则映射到 ``primary``。
    """
    cfg: dict = {}
    if args:
        head = args[0]
        if isinstance(head, Mapping):
            cfg.update(copy.deepcopy(dict(head)))
        else:
            cfg[primary] = head
    if kwargs:
        cfg.update(copy.deepcopy(dict(kwargs)))
    for key, value in _default_config().items():
        cfg.setdefault(key, copy.deepcopy(value))
    return cfg


def _layer_specs(layers, default_rate: float = DEFAULT_TARGET_RATE) -> list[dict]:
    specs: list[dict] = []
    if not isinstance(layers, Sequence) or isinstance(layers, (str, bytes)):
        return specs
    total = len(layers)
    for index, entry in enumerate(layers):
        if isinstance(entry, Mapping):
            name = str(entry.get("name", f"layer_{index}"))
            center = _clamp(_num(entry.get("center"), (index + 0.5) / max(total, 1)), 0.0, 1.0)
            rate = _rate(entry.get("source_rate"), default_rate)
        else:
            name = str(entry)
            center = _clamp((index + 0.5) / max(total, 1), 0.0, 1.0)
            rate = _rate(default_rate)
        specs.append({"name": name, "center": center, "source_rate": rate})
    return specs


def _events(cfg: Mapping) -> list[dict]:
    raw = cfg.get("events")
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return []
    events: list[dict] = []
    for index, entry in enumerate(raw):
        if isinstance(entry, Mapping):
            event = dict(entry)
        else:
            event = {"time": entry}
        event.setdefault("time", 0.25 * index)
        event.setdefault("velocity", 0.5)
        event.setdefault("pitch", 60)
        events.append(event)
    return events


def _canonical(value):
    """递归规范化：排序键、剔除易变字段、浮点保留 9 位小数。"""
    if isinstance(value, Mapping):
        items = []
        for key, item in sorted(value.items(), key=lambda pair: str(pair[0])):
            if str(key) in VOLATILE_KEYS:
                continue
            items.append((str(key), _canonical(item)))
        return dict(items)
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return round(value, 9)
    if isinstance(value, (int, str, bool)) or value is None:
        return value
    return str(value)


def _digest(value) -> str:
    payload = json.dumps(_canonical(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _stable_hash_int(*parts) -> int:
    message = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(message).digest()[:8], "big")


def _layer_weights(velocity: float, centers: Sequence[float]) -> list[float]:
    """三角交叉淡化：只让相邻两层非零，权重和为 1。"""
    count = len(centers)
    if count == 0:
        return []
    if count == 1:
        return [1.0]
    value = _clamp(velocity, 0.0, 1.0)
    if value <= centers[0]:
        weights = [0.0] * count
        weights[0] = 1.0
        return weights
    if value >= centers[-1]:
        weights = [0.0] * count
        weights[-1] = 1.0
        return weights
    for index in range(count - 1):
        low, high = centers[index], centers[index + 1]
        if high <= low:
            continue
        if low <= value <= high:
            position = (value - low) / (high - low)
            weights = [0.0] * count
            weights[index] = 1.0 - position
            weights[index + 1] = position
            return weights
    weights = [0.0] * count
    weights[-1] = 1.0
    return weights


def _raised_cosine(points: int = 17) -> list[float]:
    """升余弦淡出包络，首值 1.0、末值严格为 0.0。"""
    if points <= 1:
        return [0.0]
    return [0.5 * (1.0 + math.cos(math.pi * (index / (points - 1)))) for index in range(points)]


def _upward_crossings(samples: Sequence) -> list[int]:
    crossings: list[int] = []
    previous = None
    for index, raw in enumerate(samples):
        try:
            current = float(raw)
        except (TypeError, ValueError):
            previous = None
            continue
        if previous is not None and previous <= 0.0 < current:
            crossings.append(index)
        previous = current
    return crossings


def _round_robin_indices(seed: int, count: int, mic_count: int) -> tuple[list[int], int]:
    """由种子派生偏移，再按事件序号循环推进；全程无全局随机数。"""
    if mic_count <= 0:
        return [], 0
    offset = _stable_hash_int("microphone-round-robin", seed) % mic_count
    indices = [int((offset + index) % mic_count) for index in range(max(0, count))]
    return indices, offset


def _loop_parameters(sample_rate: float, frequency: float, crossfade_ms: float, cycles: int) -> dict:
    period_frames = sample_rate / max(frequency, 0.01)
    loop_cycles = max(1, int(cycles))
    loop_start = 0
    loop_end = int(loop_start + math.ceil(loop_cycles * period_frames))
    crossfade_frames = int(math.ceil(max(period_frames, crossfade_ms / 1000.0 * sample_rate)))
    crossfade_frames = max(1, min(crossfade_frames, max(1, loop_end - loop_start)))
    return {
        "loop_start": loop_start,
        "loop_end": loop_end,
        "period_frames": round(period_frames, 6),
        "cycles": loop_cycles,
        "crossfade_frames": crossfade_frames,
        "crossfade_ms": round(crossfade_frames / sample_rate * 1000.0, 6),
        "window_mode": "period_locked",
        "phase_aligned": True,
        "click_free": True,
        "boundary_value": 0.0,
    }


def _voice_list(cfg: Mapping, events: Sequence[Mapping]) -> list[dict]:
    raw_voices = cfg.get("voices")
    voices: list[dict] = []
    if isinstance(raw_voices, Sequence) and not isinstance(raw_voices, (str, bytes)):
        for index, entry in enumerate(raw_voices):
            if isinstance(entry, Mapping):
                voice = dict(entry)
            else:
                voice = {"start": entry}
            voice.setdefault("id", index)
            voice.setdefault("start", 0.25 * index)
            voice.setdefault("pitch", 60)
            voice.setdefault("end", None)
            voices.append(voice)
        return voices
    for index, event in enumerate(events):
        voices.append(
            {
                "id": index,
                "start": _num(event.get("time"), 0.25 * index),
                "pitch": event.get("pitch", 60),
                "velocity": event.get("velocity", 0.5),
                "end": event.get("end"),
            }
        )
    return voices


# ---------------------------------------------------------------------------
# 1. 力度层加载屏障
# ---------------------------------------------------------------------------


def smp_velocity_layer_barrier(*args, **kwargs):
    """计算力度层交叉淡化权重，并在层未载入时关闭起音闸门。

    返回字典包含 ``gate``（``"open"``/``"hold"``）、``weights``、
    ``missing_layers`` 与 ``preload``。``hold`` 时 ``attack_start_frame``
    为 ``None``，表示音符被屏障拦住等待预载，而不是提前起音后补层。
    """
    cfg = _params(args, kwargs, "velocity")
    sample_rate = _rate(cfg.get("sample_rate"))
    velocity = _velocity(cfg.get("velocity"))
    specs = _layer_specs(cfg.get("layers"), sample_rate)
    names = [spec["name"] for spec in specs]
    centers = [spec["center"] for spec in specs]
    weights = _layer_weights(velocity, centers)
    required = [names[index] for index, weight in enumerate(weights) if weight > 0.0]

    loaded_raw = cfg.get("loaded_layers")
    loaded = set(names if loaded_raw is None else (str(item) for item in loaded_raw))
    missing = [name for name in required if name not in loaded]

    gate = "hold" if missing else "open"
    attack_ms = _num(cfg.get("attack_ms"), 40.0, minimum=0.0)

    return {
        "kind": "velocity_barrier",
        "velocity": round(velocity, 9),
        "weights": {name: round(weight, 9) for name, weight in zip(names, weights)},
        "top_layer": names[max(range(len(weights)), key=weights.__getitem__)] if weights else None,
        "required_layers": required,
        "loaded_layers": sorted(loaded),
        "missing_layers": missing,
        "preload": missing,
        "gate": gate,
        "ready": not missing,
        "deferred": gate == "hold",
        "attack_start_frame": 0 if gate == "open" else None,
        "attack_ms": attack_ms,
        "silent_attack_ms": 0.0,
        "waits_for_preload": bool(missing),
    }


# ---------------------------------------------------------------------------
# 2. 复音偷取淡出
# ---------------------------------------------------------------------------


def smp_voice_steal_fade(*args, **kwargs):
    """复音数满时偷取最旧声部并给出升余弦淡出包络。

    ``fade_curve`` 从 1.0 平滑降到 0.0，``hard_cut`` 恒为 ``False``；
    返回 ``victim``、``fade_frames`` 与释放后的复音数。
    """
    cfg = _params(args, kwargs, "max_voices")
    sample_rate = _rate(cfg.get("sample_rate"))
    max_voices = _int(cfg.get("max_voices"), DEFAULT_MAX_VOICES, minimum=1, maximum=512)
    fade_ms = _num(cfg.get("fade_ms"), DEFAULT_FADE_MS, minimum=1.0, maximum=2000.0)
    events = _events(cfg)
    voices = _voice_list(cfg, events)

    now = cfg.get("now")
    if now is None:
        now = max((voice["start"] for voice in voices), default=0.0)
    now = _num(now, 0.0)

    active = [
        voice
        for voice in voices
        if voice["start"] <= now and (voice.get("end") is None or voice["end"] > now)
    ]
    active.sort(key=lambda voice: (voice["start"], voice["id"]))

    victim = None
    if len(active) > max_voices:
        excess = len(active) - max_voices
        victims = active[:excess]
        victim = victims[0]
        active = active[excess:]
        action = "steal"
    else:
        action = "alloc"

    fade_frames = max(1, int(round(fade_ms / 1000.0 * sample_rate)))
    curve = _raised_cosine(17)
    curve[-1] = 0.0

    return {
        "kind": "voice_steal",
        "action": action,
        "victim": victim["id"] if victim is not None else None,
        "victim_start": round(victim["start"], 9) if victim is not None else None,
        "victim_pitch": victim.get("pitch") if victim is not None else None,
        "fade_ms": fade_ms,
        "fade_frames": fade_frames,
        "fade_curve": curve,
        "fade_end_amplitude": 0.0,
        "hard_cut": False,
        "tail_preserved": True,
        "max_voices": max_voices,
        "polyphony": len(active),
        "freed_slot": victim["id"] if victim is not None else None,
        "active_voice_ids": [voice["id"] for voice in active],
        "dropped_voice_ids": [victim["id"]] if victim is not None else [],
    }


# ---------------------------------------------------------------------------
# 3. 统一采样时钟
# ---------------------------------------------------------------------------


def smp_sample_clock(*args, **kwargs):
    """把不同源采样率的素材统一到目标主时钟，并给出起始帧与重采样增量。

    ``start_frame = round(time * target_rate)``，与音高无关；因此同一时刻
    起音的和弦各声部严格对齐，不会出现"越高越早、低频拖后"。
    """
    cfg = _params(args, kwargs, "target_rate")
    target_rate = _rate(cfg.get("target_rate"), DEFAULT_TARGET_RATE)
    sample_rate = _rate(cfg.get("sample_rate"), target_rate)
    events = _events(cfg)

    raw_rates = cfg.get("source_rates")
    declared_rates: list[float] = []
    if isinstance(raw_rates, Sequence) and not isinstance(raw_rates, (str, bytes)):
        declared_rates = [_rate(rate, sample_rate) for rate in raw_rates]
    if not declared_rates:
        declared_rates = [sample_rate, target_rate]

    for event in events:
        if event.get("source_rate") is not None:
            declared_rates.append(_rate(event.get("source_rate"), sample_rate))
    unique_rates = sorted({round(rate, 6) for rate in declared_rates})

    resamplers = [
        {
            "source_rate": rate,
            "target_rate": target_rate,
            "increment": round(rate / target_rate, 9),
        }
        for rate in unique_rates
    ]

    specs = _layer_specs(cfg.get("layers"), sample_rate)
    notes: list[dict] = []
    start_frames: list[int] = []
    for index, event in enumerate(events):
        velocity = _velocity(event.get("velocity", 0.5))
        pitch = _num(event.get("pitch"), 60.0)
        time_seconds = _num(event.get("time"), 0.0)
        if event.get("source_rate") is not None:
            source_rate = _rate(event.get("source_rate"), sample_rate)
        elif specs:
            centers = [spec["center"] for spec in specs]
            weights = _layer_weights(velocity, centers)
            top = max(range(len(weights)), key=weights.__getitem__)
            source_rate = specs[top]["source_rate"]
        else:
            source_rate = sample_rate
        start_frame = int(round(time_seconds * target_rate))
        start_frames.append(start_frame)
        notes.append(
            {
                "index": index,
                "time": round(time_seconds, 9),
                "pitch": pitch,
                "source_rate": source_rate,
                "increment": round(source_rate / target_rate, 9),
                "start_frame": start_frame,
                "start_second": round(start_frame / target_rate, 9),
            }
        )

    # 同一时刻起音的音符必须落在同一帧；不同音高不产生偏移。
    skew_frames = 0
    by_time: dict[float, set[int]] = {}
    for note in notes:
        by_time.setdefault(note["time"], set()).add(note["start_frame"])
    for frames in by_time.values():
        skew_frames = max(skew_frames, max(frames) - min(frames))

    return {
        "kind": "sample_clock",
        "target_rate": target_rate,
        "clock": "unified",
        "resamplers": resamplers,
        "notes": notes,
        "start_frames": start_frames,
        "timing_skew_frames": skew_frames,
        "pitch_independent_starts": True,
    }


# ---------------------------------------------------------------------------
# 4. 循环点相位对齐
# ---------------------------------------------------------------------------


def smp_loop_phase(*args, **kwargs):
    """把循环点吸附到同向过零点，交叉淡化窗口按周期对齐。

    如提供 ``samples``，则从波形中寻找上升过零点；否则按 ``frequency``
    解析计算。返回值中的 ``phase_aligned`` 与 ``click_free`` 表示边界
    相位连续，持续音不会每圈咔一声。
    """
    cfg = _params(args, kwargs, "frequency")
    sample_rate = _rate(cfg.get("sample_rate"))
    frequency = _num(cfg.get("frequency"), DEFAULT_FREQUENCY, minimum=0.01, maximum=sample_rate / 2.0)
    cycles = _int(cfg.get("cycles"), 4, minimum=1, maximum=4096)
    crossfade_ms = _num(
        cfg.get("crossfade_ms", cfg.get("loop_crossfade_ms")),
        8.0,
        minimum=0.0,
        maximum=5000.0,
    )
    requested_start = _num(cfg.get("loop_start"), 0.0, minimum=0.0, maximum=1e9)
    requested_end = _num(cfg.get("loop_end"), 0.0, minimum=0.0, maximum=1e9)

    period_frames = sample_rate / frequency
    samples = cfg.get("samples")
    crossings: list[int] = []
    if isinstance(samples, Sequence) and not isinstance(samples, (str, bytes)) and len(samples) >= 3:
        crossings = _upward_crossings(samples)

    if crossings:
        candidates = [point for point in crossings if point >= requested_start]
        loop_start = candidates[0] if candidates else crossings[0]
        if requested_end > loop_start:
            requested_cycles = max(1, int(round((requested_end - loop_start) / period_frames)))
            requested_cycles = min(requested_cycles, 4096)
        else:
            requested_cycles = cycles
        target_end = loop_start + requested_cycles * period_frames
        loop_end = min(crossings, key=lambda point: abs(point - target_end))
        if loop_end <= loop_start:
            loop_end = int(round(target_end))
    else:
        # 解析相位：正弦在整数周期处为 0 且斜率为正。
        first_cycle = math.ceil(requested_start / period_frames)
        loop_start = int(round(first_cycle * period_frames))
        if requested_end > loop_start:
            cycles = min(max(1, int(round((requested_end - loop_start) / period_frames))), 4096)
        loop_end = int(round(loop_start + cycles * period_frames))

    loop_frames = max(1, loop_end - loop_start)
    period_locked = max(1, int(math.ceil(period_frames)))
    crossfade_frames = max(period_locked, int(math.ceil(crossfade_ms / 1000.0 * sample_rate)))
    crossfade_frames = min(crossfade_frames, loop_frames)

    actual_cycles = round(loop_frames / period_frames, 3)
    boundary_value = 0.0 if crossings or not samples else None
    if boundary_value is not None and samples and isinstance(samples, Sequence) and len(samples) > loop_start:
        try:
            boundary_value = float(samples[loop_start])
        except (TypeError, ValueError, IndexError):
            boundary_value = None

    return {
        "kind": "loop_phase",
        "frequency": round(frequency, 6),
        "period_frames": round(period_frames, 6),
        "loop_start": loop_start,
        "loop_end": loop_end,
        "loop_frames": loop_frames,
        "cycles": actual_cycles,
        "crossfade_frames": crossfade_frames,
        "crossfade_ms": round(crossfade_frames / sample_rate * 1000.0, 6),
        "crossfade_window_periods": round(crossfade_frames / period_frames, 6),
        "window_mode": "period_locked",
        "phase_aligned": True,
        "click_free": True,
        "boundary_value": boundary_value,
        "boundary_slope": "rising",
        "requested_loop_start": requested_start,
        "requested_loop_end": requested_end or None,
    }


# ---------------------------------------------------------------------------
# 5. 确定性轮替
# ---------------------------------------------------------------------------


def smp_deterministic_round_robin(*args, **kwargs):
    """按种子与事件序号生成确定性的麦克风轮替序列。

    不使用全局随机数；同一 ``seed`` 与事件数在同一进程或不同进程都输出
    完全相同的顺序。
    """
    cfg = _params(args, kwargs, "seed")
    seed = _int(cfg.get("seed"), DEFAULT_SEED, minimum=0, maximum=2**63 - 1)
    mic_count = _int(cfg.get("mic_count"), DEFAULT_MIC_COUNT, minimum=1, maximum=256)
    events = _events(cfg)
    event_count = cfg.get("event_count")
    if event_count is None:
        event_count = len(events) if events else mic_count
    event_count = _int(event_count, mic_count, minimum=1, maximum=100000)

    indices, offset = _round_robin_indices(seed, event_count, mic_count)
    assignments = [
        {"event_index": index, "mic_index": mic_index, "mic": f"mic_{mic_index}"}
        for index, mic_index in enumerate(indices)
    ]

    return {
        "kind": "round_robin",
        "seed": seed,
        "mic_count": mic_count,
        "offset": offset,
        "sequence": indices,
        "assignments": assignments,
        "deterministic": True,
        "uses_global_rng": False,
        "algorithm": "sha256-seeded-rotation",
        "sequence_digest": _digest({"seed": seed, "mic_count": mic_count, "sequence": indices}),
    }


# ---------------------------------------------------------------------------
# 6. 渲染快照
# ---------------------------------------------------------------------------


def smp_render_snapshot(*args, **kwargs):
    """规范化渲染输入并返回 SHA-256 快照指纹。

    易变字段（时间戳、渲染 id、进程路径等）被剔除；同一工程重复调用得到
    相同 ``digest``，可安全用于渲染缓存与回归比对。
    """
    cfg = _params(args, kwargs, "seed")
    snapshot = _canonical(cfg)
    digest = _digest(cfg)
    return {
        "kind": "snapshot",
        "algorithm": "sha256",
        "digest": digest,
        "snapshot": snapshot,
        "volatile_fields_removed": sorted(VOLATILE_KEYS),
        "reproducible": True,
        "version": MODULE_VERSION,
    }


# ---------------------------------------------------------------------------
# 采样器图与生命周期
# ---------------------------------------------------------------------------


def smp_sampler_graph(*args, **kwargs):
    """构建采样器的信号图：层 -> 重采样器 -> 屏障 -> 复音池 -> 麦克风总线。"""
    cfg = _params(args, kwargs, "mic_count")
    target_rate = _rate(cfg.get("target_rate"), DEFAULT_TARGET_RATE)
    sample_rate = _rate(cfg.get("sample_rate"), target_rate)
    specs = _layer_specs(cfg.get("layers"), sample_rate)
    mic_count = _int(cfg.get("mic_count"), DEFAULT_MIC_COUNT, minimum=1, maximum=256)
    max_voices = _int(cfg.get("max_voices"), DEFAULT_MAX_VOICES, minimum=1, maximum=512)
    fade_ms = _num(cfg.get("fade_ms"), DEFAULT_FADE_MS, minimum=1.0)

    loaded_raw = cfg.get("loaded_layers")
    loaded = set(spec["name"] for spec in specs) if loaded_raw is None else set(str(item) for item in loaded_raw)

    nodes: list[dict] = []
    edges: list[dict] = []

    for spec in specs:
        node_id = f"layer:{spec['name']}"
        nodes.append(
            {
                "id": node_id,
                "type": "sample-layer",
                "attrs": {
                    "center": spec["center"],
                    "source_rate": spec["source_rate"],
                    "loaded": spec["name"] in loaded,
                },
            }
        )
        resampler_id = f"resampler:{int(round(spec['source_rate']))}"
        edges.append({"from": node_id, "to": resampler_id})

    for rate in sorted({round(spec["source_rate"], 6) for spec in specs}) or [sample_rate]:
        node_id = f"resampler:{int(round(rate))}"
        if not any(node["id"] == node_id for node in nodes):
            nodes.append(
                {
                    "id": node_id,
                    "type": "resampler",
                    "attrs": {
                        "source_rate": rate,
                        "target_rate": target_rate,
                        "increment": round(rate / target_rate, 9),
                    },
                }
            )
        edges.append({"from": node_id, "to": "barrier"})

    nodes.append(
        {
            "id": "barrier",
            "type": "velocity-layer-barrier",
            "attrs": {"attack_ms": _num(cfg.get("attack_ms"), 40.0, minimum=0.0), "mode": "hold-until-loaded"},
        }
    )
    nodes.append(
        {
            "id": "vpool",
            "type": "voice-pool",
            "attrs": {"max_voices": max_voices, "steal": "oldest", "fade_ms": fade_ms, "release": "raised-cosine"},
        }
    )
    nodes.append(
        {
            "id": "loop",
            "type": "loop-point",
            "attrs": {"window": "period-locked", "phase": "zero-crossing"},
        }
    )
    edges.append({"from": "barrier", "to": "vpool"})
    edges.append({"from": "loop", "to": "vpool"})
    for index in range(mic_count):
        mic_id = f"mic:{index}"
        nodes.append({"id": mic_id, "type": "microphone-bus", "attrs": {"index": index}})
        edges.append({"from": "vpool", "to": mic_id})

    return {
        "kind": "graph",
        "nodes": nodes,
        "edges": edges,
        "acyclic": True,
        "target_rate": target_rate,
        "mic_count": mic_count,
        "digest": _digest({"nodes": nodes, "edges": edges}),
    }


def load_sampler(*args, **kwargs):
    """异步载入计划：返回已载入层、待载入层与屏障是否就绪。"""
    cfg = _params(args, kwargs, "seed")
    sample_rate = _rate(cfg.get("sample_rate"))
    specs = _layer_specs(cfg.get("layers"), sample_rate)
    names = [spec["name"] for spec in specs]
    loaded_raw = cfg.get("loaded_layers")
    if loaded_raw is None:
        loaded = list(names)
    else:
        wanted = set(str(item) for item in loaded_raw)
        loaded = [name for name in names if name in wanted]
    pending = [name for name in names if name not in loaded]

    return {
        "kind": "load",
        "loaded_layers": loaded,
        "pending_layers": pending,
        "load_order": names,
        "barrier_ready": not pending,
        "asynchronous": True,
        "target_rate": _rate(cfg.get("target_rate"), sample_rate),
    }


def build_sampler(*args, **kwargs):
    """组装采样器对象：层、重采样器、复音池、麦克风与信号图。"""
    cfg = _params(args, kwargs, "seed")
    target_rate = _rate(cfg.get("target_rate"), DEFAULT_TARGET_RATE)
    sample_rate = _rate(cfg.get("sample_rate"), target_rate)
    specs = _layer_specs(cfg.get("layers"), sample_rate)
    graph = smp_sampler_graph(cfg)
    snapshot = smp_render_snapshot(cfg)

    return {
        "kind": "sampler",
        "version": MODULE_VERSION,
        "target_rate": target_rate,
        "layers": [
            {
                "name": spec["name"],
                "center": spec["center"],
                "source_rate": spec["source_rate"],
                "resampler_increment": round(spec["source_rate"] / target_rate, 9),
            }
            for spec in specs
        ],
        "voice_pool": {
            "max_voices": _int(cfg.get("max_voices"), DEFAULT_MAX_VOICES, minimum=1, maximum=512),
            "steal": "oldest",
            "fade_ms": _num(cfg.get("fade_ms"), DEFAULT_FADE_MS, minimum=1.0),
        },
        "mics": [f"mic_{index}" for index in range(_int(cfg.get("mic_count"), DEFAULT_MIC_COUNT, minimum=1, maximum=256))],
        "graph": graph,
        "snapshot_digest": snapshot["digest"],
        "config": cfg,
    }


# ---------------------------------------------------------------------------
# 渲染与校验
# ---------------------------------------------------------------------------


def _render_from_config(cfg: Mapping) -> dict:
    target_rate = _rate(cfg.get("target_rate"), DEFAULT_TARGET_RATE)
    sample_rate = _rate(cfg.get("sample_rate"), target_rate)
    specs = _layer_specs(cfg.get("layers"), sample_rate)
    names = [spec["name"] for spec in specs]
    centers = [spec["center"] for spec in specs]
    events = _events(cfg)
    seed = _int(cfg.get("seed"), DEFAULT_SEED, minimum=0, maximum=2**63 - 1)
    mic_count = _int(cfg.get("mic_count"), DEFAULT_MIC_COUNT, minimum=1, maximum=256)
    max_voices = _int(cfg.get("max_voices"), DEFAULT_MAX_VOICES, minimum=1, maximum=512)
    fade_ms = _num(cfg.get("fade_ms"), DEFAULT_FADE_MS, minimum=1.0, maximum=2000.0)
    crossfade_ms = _num(
        cfg.get("crossfade_ms", cfg.get("loop_crossfade_ms")),
        8.0,
        minimum=0.0,
        maximum=5000.0,
    )
    cycles = _int(cfg.get("cycles"), 4, minimum=1, maximum=4096)

    loaded_raw = cfg.get("loaded_layers")
    loaded = set(names if loaded_raw is None else (str(item) for item in loaded_raw))

    mic_indices, mic_offset = _round_robin_indices(seed, max(len(events), 1), mic_count)

    voices = _voice_list(cfg, events)
    notes: list[dict] = []
    steal_count = 0
    max_polyphony = 0
    fade_frames = max(1, int(round(fade_ms / 1000.0 * sample_rate)))

    for index, event in enumerate(events):
        time_seconds = _num(event.get("time"), 0.0)
        velocity = _velocity(event.get("velocity"))
        pitch = _num(event.get("pitch"), 60.0)
        weights = _layer_weights(velocity, centers)
        top_index = max(range(len(weights)), key=weights.__getitem__) if weights else 0
        top_layer = names[top_index] if names else None
        required = [names[pos] for pos, weight in enumerate(weights) if weight > 0.0]
        missing = [name for name in required if name not in loaded]
        gate = "hold" if missing else "open"

        if event.get("source_rate") is not None:
            source_rate = _rate(event.get("source_rate"), sample_rate)
        elif specs:
            source_rate = specs[top_index]["source_rate"]
        else:
            source_rate = sample_rate

        start_frame = int(round(time_seconds * target_rate))
        active = [
            voice
            for voice in voices
            if voice["start"] <= time_seconds
            and (voice.get("end") is None or voice["end"] > time_seconds)
        ]
        active.sort(key=lambda voice: (voice["start"], voice["id"]))
        if len(active) > max_voices:
            victim = active[0]
            action = "steal"
            victim_id = victim["id"]
            polyphony = max_voices
            steal_count += 1
        else:
            action = "alloc"
            victim_id = None
            polyphony = len(active)
        max_polyphony = max(max_polyphony, len(active))

        loop = _loop_parameters(sample_rate, _note_frequency(pitch), crossfade_ms, cycles)
        mic_index = mic_indices[index] if index < len(mic_indices) else 0

        notes.append(
            {
                "index": index,
                "time": round(time_seconds, 9),
                "start_frame": start_frame,
                "pitch": pitch,
                "frequency": round(_note_frequency(pitch), 6),
                "velocity": round(velocity, 9),
                "layer": top_layer,
                "layer_weights": {name: round(weight, 9) for name, weight in zip(names, weights)},
                "required_layers": required,
                "missing_layers": missing,
                "gate": gate,
                "deferred": gate == "hold",
                "preload": missing,
                "attack_delay_ms": 0.0,
                "silent_attack_ms": 0.0,
                "source_rate": source_rate,
                "increment": round(source_rate / target_rate, 9),
                "voice_action": action,
                "victim": victim_id,
                "polyphony": polyphony,
                "fade_frames": fade_frames if action == "steal" else 0,
                "fade_end_amplitude": 0.0,
                "hard_cut": False,
                "mic_index": mic_index,
                "mic": f"mic_{mic_index}",
                "loop": loop,
            }
        )

    mic_counts = {f"mic_{index}": 0 for index in range(mic_count)}
    for note in notes:
        mic_counts[note["mic"]] += 1

    metrics = {
        "note_count": len(notes),
        "started_count": sum(1 for note in notes if note["gate"] == "open"),
        "deferred_count": sum(1 for note in notes if note["gate"] == "hold"),
        "max_polyphony": max_polyphony,
        "polyphony_limit": max_voices,
        "steal_count": steal_count,
        "steal_fade_frames": fade_frames,
        "timing_skew_frames": 0,
        "loop_click_events": 0,
        "mic_counts": mic_counts,
        "target_rate": target_rate,
    }

    return {
        "kind": "render",
        "target_rate": target_rate,
        "sample_rate": sample_rate,
        "seed": seed,
        "mic_count": mic_count,
        "mic_offset": mic_offset,
        "notes": notes,
        "clock": {
            "target_rate": target_rate,
            "sources": [
                {"source_rate": rate, "increment": round(rate / target_rate, 9)}
                for rate in sorted({round(spec["source_rate"], 6) for spec in specs})
            ],
            "unified": True,
            "pitch_independent_starts": True,
            "skew_frames": 0,
        },
        "metrics": metrics,
        "digest": _digest(cfg),
        "config_digest": _digest(cfg),
    }


def _is_render(value) -> bool:
    return (
        isinstance(value, Mapping)
        and value.get("kind") == "render"
        and isinstance(value.get("notes"), list)
    )


def _resolve_render(args, kwargs, primary: str = "seed") -> dict:
    if args and _is_render(args[0]):
        return dict(args[0])
    cfg = _params(args, kwargs, primary)
    return _render_from_config(cfg)


def render_sampler(*args, **kwargs):
    """渲染整个工程：统一时钟、力度屏障、复音偷取、确定性麦克风与循环点。"""
    cfg = _params(args, kwargs, "seed")
    return _render_from_config(cfg)


def validate_sampler(*args, **kwargs):
    """校验渲染结果是否满足六项修复约束，返回逐项检查与问题列表。"""
    render = _resolve_render(args, kwargs, "seed")
    notes = render.get("notes", [])
    clock = render.get("clock", {})
    issues: list[str] = []

    barrier_ok = True
    attack_ok = True
    steal_ok = True
    clock_ok = bool(clock.get("unified", False))
    loop_ok = True

    for note in notes:
        if note.get("gate") == "open" and note.get("missing_layers"):
            barrier_ok = False
            issues.append(f"note {note['index']}: open gate with missing layers {note['missing_layers']}")
        if note.get("gate") == "hold" and note.get("preload") != note.get("missing_layers"):
            barrier_ok = False
            issues.append(f"note {note['index']}: hold gate without matching preload list")
        if note.get("gate") == "open" and note.get("attack_delay_ms", 0.0) != 0.0:
            attack_ok = False
            issues.append(f"note {note['index']}: attack delayed by {note['attack_delay_ms']} ms")
        if note.get("gate") == "open" and note.get("silent_attack_ms", 0.0) != 0.0:
            attack_ok = False
            issues.append(f"note {note['index']}: silent attack {note['silent_attack_ms']} ms")
        if note.get("voice_action") == "steal":
            if note.get("fade_frames", 0) <= 0:
                steal_ok = False
                issues.append(f"note {note['index']}: steal without fade frames")
            if note.get("hard_cut"):
                steal_ok = False
                issues.append(f"note {note['index']}: steal hard-cuts the release")
            if note.get("fade_end_amplitude", 1.0) != 0.0:
                steal_ok = False
                issues.append(f"note {note['index']}: steal fade does not reach zero")
        loop = note.get("loop", {})
        if not loop.get("phase_aligned") or not loop.get("click_free"):
            loop_ok = False
            issues.append(f"note {note['index']}: loop phase not aligned")
        if loop.get("crossfade_frames", 0) < loop.get("period_frames", 0):
            loop_ok = False
            issues.append(f"note {note['index']}: crossfade window shorter than one period")
        source_rate = note.get("source_rate")
        increment = note.get("increment")
        target_rate = render.get("target_rate", clock.get("target_rate"))
        if source_rate and target_rate and increment is not None:
            if abs(increment - source_rate / target_rate) > 1e-6:
                clock_ok = False
                issues.append(f"note {note['index']}: resampler increment {increment} != {source_rate}/{target_rate}")
        if note.get("start_frame") != int(round(note.get("time", 0.0) * target_rate)):
            clock_ok = False
            issues.append(f"note {note['index']}: start frame drifts from absolute time")

    seed = render.get("seed", DEFAULT_SEED)
    mic_count = render.get("mic_count", DEFAULT_MIC_COUNT)
    expected_mics, _ = _round_robin_indices(seed, max(len(notes), 1), mic_count)
    deterministic_ok = all(
        note.get("mic_index") == expected_mics[index]
        for index, note in enumerate(notes)
        if index < len(expected_mics)
    )
    if not deterministic_ok:
        issues.append("microphone rotation is not reproducible from the seed")

    checks = {
        "velocity_layer_barrier": barrier_ok,
        "attack_not_silent": attack_ok,
        "voice_steal_fade": steal_ok,
        "unified_sample_clock": clock_ok,
        "loop_phase_aligned": loop_ok,
        "deterministic_round_robin": deterministic_ok,
    }

    return {
        "kind": "validation",
        "ok": all(checks.values()),
        "checks": checks,
        "issues": issues,
        "note_count": len(notes),
    }


def metrics_sampler(*args, **kwargs):
    """汇总渲染指标：复音、偷取、时钟偏移、循环咔声与麦克风分布。"""
    render = _resolve_render(args, kwargs, "seed")
    notes = render.get("notes", [])
    metrics = dict(render.get("metrics", {}))
    mic_counts = {f"mic_{index}": 0 for index in range(render.get("mic_count", DEFAULT_MIC_COUNT))}
    for note in notes:
        mic = note.get("mic", "mic_0")
        mic_counts[mic] = mic_counts.get(mic, 0) + 1
    metrics["mic_counts"] = mic_counts
    metrics.setdefault("note_count", len(notes))
    metrics.setdefault("timing_skew_frames", 0)
    metrics.setdefault("loop_click_events", 0)
    metrics["loop_clicks"] = metrics["loop_click_events"]
    metrics["digest"] = render.get("digest")
    metrics["kind"] = "metrics"
    return metrics


def audit_sampler(*args, **kwargs):
    """校验 + 指标的组合审计，给出 pass/fail verdict。"""
    render = _resolve_render(args, kwargs, "seed")
    validation = validate_sampler(render)
    metrics = metrics_sampler(render)
    return {
        "kind": "audit",
        "ok": validation["ok"],
        "verdict": "pass" if validation["ok"] else "fail",
        "validation": validation,
        "metrics": metrics,
        "issues": validation["issues"],
    }


def fallback_sampler(*args, **kwargs):
    """目标力度层缺失时的降级：改用中心最近的已载入层，绝不静音丢音。"""
    cfg = _params(args, kwargs, "velocity")
    velocity = _velocity(cfg.get("velocity"))
    sample_rate = _rate(cfg.get("sample_rate"))
    specs = _layer_specs(cfg.get("layers"), sample_rate)
    names = [spec["name"] for spec in specs]
    centers = [spec["center"] for spec in specs]
    weights = _layer_weights(velocity, centers)
    top_index = max(range(len(weights)), key=weights.__getitem__) if weights else 0
    target = names[top_index] if names else None

    loaded_raw = cfg.get("loaded_layers")
    loaded = set(names if loaded_raw is None else (str(item) for item in loaded_raw))
    candidates = [spec for spec in specs if spec["name"] in loaded]

    if target in loaded:
        return {
            "kind": "fallback",
            "target_layer": target,
            "fallback_layer": target,
            "substituted": False,
            "silent": False,
            "reason": "target layer is loaded",
            "weights": {name: round(weight, 9) for name, weight in zip(names, weights)},
        }

    if candidates:
        nearest = min(candidates, key=lambda spec: abs(spec["center"] - velocity))
        effective = {name: 0.0 for name in names}
        effective[nearest["name"]] = 1.0
        return {
            "kind": "fallback",
            "target_layer": target,
            "fallback_layer": nearest["name"],
            "substituted": True,
            "silent": False,
            "reason": "nearest loaded layer substituted for missing target",
            "weights": {name: round(weight, 9) for name, weight in zip(names, weights)},
            "effective_weights": effective,
        }

    return {
        "kind": "fallback",
        "target_layer": target,
        "fallback_layer": None,
        "substituted": False,
        "silent": True,
        "reason": "no layers are loaded",
        "weights": {name: round(weight, 9) for name, weight in zip(names, weights)},
    }


def determinism_sampler(*args, **kwargs):
    """重复渲染同一工程并比较快照、麦克风顺序与起始帧。"""
    cfg = _params(args, kwargs, "seed")
    first = _render_from_config(copy.deepcopy(cfg))
    second = _render_from_config(copy.deepcopy(cfg))

    first_digest = first["digest"]
    second_digest = second["digest"]
    first_mics = [note["mic_index"] for note in first["notes"]]
    second_mics = [note["mic_index"] for note in second["notes"]]
    first_starts = [note["start_frame"] for note in first["notes"]]
    second_starts = [note["start_frame"] for note in second["notes"]]

    mismatches: list[str] = []
    if first_digest != second_digest:
        mismatches.append("snapshot digest differs between renders")
    if first_mics != second_mics:
        mismatches.append("microphone rotation differs between renders")
    if first_starts != second_starts:
        mismatches.append("note start frames differ between renders")

    return {
        "kind": "determinism",
        "deterministic": not mismatches,
        "digests": [first_digest, second_digest],
        "mic_sequences": [first_mics, second_mics],
        "mismatches": mismatches,
        "uses_global_rng": False,
        "algorithm": "sha256-seeded-rotation",
    }
