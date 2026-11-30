from __future__ import annotations

import os
import re
import select
import subprocess
import time
from pathlib import Path
from typing import IO, Final, Protocol

from omarchy_audio.model import (
    COALESCE_SECONDS,
    InvalidVolumeError,
    Zone,
    apply_deadline,
    zone_for_volume,
)
from omarchy_audio.runtime import (
    AudioRuntimeError,
    ApplyResult,
    FILTER_CHAIN_ENGINE,
    PresetPending,
    apply_profile,
    cap_speaker_gain,
    clear_fast_engine_state,
    default_sink,
    engine_identity,
    fast_apply_engine_volume,
    fast_engine_state,
    physical_volume,
    route_engine_now,
    selected_engine,
    socket_identity,
    socket_path,
    tracks_volume,
)
from omarchy_audio.server import LocalServer, ServerUnavailable


PROFILE_AUDIT_SECONDS: Final = 30.0
ENGINE_ECHO_WINDOW_SECONDS: Final = 0.08
SINK_CHANGE_PATTERN: Final = re.compile(r"^Event 'change' on sink #(\d+)$")


class SubscriptionProcess(Protocol):
    @property
    def stdout(self) -> IO[str] | None: ...

    def poll(self) -> int | None: ...

    def terminate(self) -> None: ...

    def kill(self) -> None: ...

    def wait(self, timeout: float | None = None) -> int: ...


def event_requires_check(line: str) -> bool:
    lowered = line.lower()
    return " on sink " in lowered or " on server " in lowered


def stream_event(line: str) -> bool:
    lowered = line.lower()
    return " on sink-input " in lowered and ("'new'" in lowered or "'change'" in lowered)


def print_transition(result: ApplyResult) -> None:
    print(
        f"speaker-dsp zone={result.zone} volume={result.volume}% "
        f"cutoff={result.cutoff_hz}Hz speaker_active={str(result.speaker_active).lower()}",
        flush=True,
    )


def coalesced_deadline(
    pending_at: float | None,
    event_at: float,
    last_apply_at: float,
) -> float:
    candidate = apply_deadline(event_at, last_apply_at)
    return candidate if pending_at is None else min(pending_at, candidate)


def stop_subscription(process: SubscriptionProcess) -> None:
    try:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=1.0)
    finally:
        if process.stdout is not None:
            process.stdout.close()


def hold_gain_ceiling() -> None:
    """The speakers' gain rule once (runtime.cap_speaker_gain), each correction logged."""
    try:
        for line in cap_speaker_gain():
            print(line, flush=True)
    except AudioRuntimeError as error:
        print(f"speaker-gain: {error}", flush=True)


def _run_event_loop(
    process: SubscriptionProcess,
    path: Path,
    server: LocalServer,
    initial: ApplyResult,
    *,
    _initial_gain_checked: bool = False,
) -> int:
    if process.stdout is None:
        raise AudioRuntimeError(detail="pactl subscription has no output stream")

    current_zone: Zone = initial.zone
    current_volume = initial.volume
    current_sink = initial.default_sink
    current_identity = socket_identity(path)
    try:
        current_engine = engine_identity()
    except AudioRuntimeError:
        current_engine = None
    socket_reconnected = False
    last_apply_at = time.monotonic()
    next_audit_at = last_apply_at + PROFILE_AUDIT_SECONDS
    pending_at: float | None = None
    suppress_engine_echo_until = (
        last_apply_at + ENGINE_ECHO_WINDOW_SECONDS
        if initial.changes and fast_engine_state() is not None
        else 0.0
    )
    # The gain rule is checked at start, on every stream, sink or default change, and with
    # each audit; True means a check is due.
    gain_due = not _initial_gain_checked
    partial = b""

    while True:
        now = time.monotonic()
        deadlines = (next_audit_at,) if pending_at is None else (pending_at, next_audit_at)
        timeout = max(0.0, min(1.0, min(deadlines) - now))
        ready, _, _ = select.select((process.stdout,), (), (), timeout)
        if ready:
            # Everything pactl has written so far, as one batch: a burst (EasyEffects'
            # sink going, then the default changing) is handled in one pass, and no line
            # is left waiting in a read buffer that select() cannot see.
            chunk = os.read(process.stdout.fileno(), 65536)
            if not chunk:
                code = process.poll()
                raise AudioRuntimeError(detail=f"pactl subscription exited with {code}")
            *lines, partial = (partial + chunk).split(b"\n")
            events = [line.decode(errors="replace") for line in lines]
            non_empty = [line.strip() for line in events if line.strip()]

            # Fast path (<5 ms, 2 subprocesses; 0 on self-echo) for pure sink-change events
            # while a filter-chain Studio / Warm · Deep profile is active and cached.
            fast_state = fast_engine_state()
            now_ev = time.monotonic()
            if (
                non_empty
                and fast_state is not None
                and not gain_due
                and pending_at is None
                and now_ev < next_audit_at
                and socket_identity(path) == current_identity
            ):
                sink_matches = [SINK_CHANGE_PATTERN.match(line) for line in non_empty]
                if all(m is not None for m in sink_matches):
                    changed_indices = {int(m.group(1)) for m in sink_matches if m is not None}
                    if now_ev < suppress_engine_echo_until:
                        changed_indices.discard(fast_state.engine_index)
                        if not changed_indices:
                            # Self-echo from our own pw-cli set-param: ignore at zero cost.
                            continue
                    if changed_indices == {fast_state.speaker_index}:
                        fast_result = fast_apply_engine_volume(current_zone, current_volume)
                        if fast_result is not None:
                            previous_zone = current_zone
                            current_zone = fast_result.zone
                            current_volume = fast_result.volume
                            current_sink = fast_result.default_sink
                            last_apply_at = time.monotonic()
                            if fast_result.changes:
                                suppress_engine_echo_until = (
                                    last_apply_at + ENGINE_ECHO_WINDOW_SECONDS
                                )
                            if current_zone != previous_zone:
                                print_transition(fast_result)
                            continue

            if any(stream_event(line) or event_requires_check(line) for line in events) and (
                selected_engine() == FILTER_CHAIN_ENGINE
            ):
                # Warm · Deep / Studio routing rule, at once and before the volume-law
                # apply these events may also schedule: the engine takes the default the
                # instant EasyEffects' sink is gone or the speakers are chosen again, and
                # strays and the engine sink's level are put right.
                try:
                    route_engine_now()
                except AudioRuntimeError as error:
                    print(f"speaker-engine routing: {error}", flush=True)
            gain_due = gain_due or any(stream_event(line) or event_requires_check(line) for line in events)
            if any(event_requires_check(line) for line in events):
                # A volume-following preset must catch up at once: until it does, a
                # quiet-level bass contour plays at the new, louder volume.
                pending_at = (
                    time.monotonic()
                    if tracks_volume()
                    else coalesced_deadline(pending_at, time.monotonic(), last_apply_at)
                )

        if gain_due:
            # Every engine and profile, Off included: a level above 100 % into the speakers
            # comes down on the event that raised it; the audit catches anything missed.
            gain_due = False
            hold_gain_ceiling()

        next_identity = socket_identity(path)
        if next_identity != current_identity:
            socket_reconnected = next_identity is not None
            current_identity = next_identity
            if socket_reconnected:
                pending_at = coalesced_deadline(
                    pending_at,
                    time.monotonic(),
                    last_apply_at,
                )

        now = time.monotonic()
        audit_due = now >= next_audit_at
        event_due = pending_at is not None and now >= pending_at
        if not audit_due and not event_due:
            continue

        try:
            volume = physical_volume()
            next_zone = zone_for_volume(volume, current_zone)
            next_sink = default_sink()
            # A restarted speaker engine comes back with its file defaults (the safe 100 %
            # ceiling), so its volume law is re-sent as soon as the new node appears.
            next_engine = engine_identity()
        except (AudioRuntimeError, InvalidVolumeError) as error:
            # SoundWire / PipeWire may transiently report 0 speaker sinks while re-enumerating
            # across s2idle wake or module reload; retry shortly instead of crashing the daemon.
            print(f"speaker-dsp transient state: {error}", flush=True)
            clear_fast_engine_state()
            pending_at = time.monotonic() + COALESCE_SECONDS
            next_audit_at = max(next_audit_at, pending_at)
            continue

        engine_restarted = next_engine is not None and next_engine != current_engine
        current_engine = next_engine
        requires_apply = (
            audit_due
            or next_zone != current_zone
            or (volume != current_volume and tracks_volume())
            or next_sink != current_sink
            or socket_reconnected
            or engine_restarted
        )
        pending_at = None
        gain_due = gain_due or audit_due
        if not requires_apply:
            continue

        previous_zone = current_zone
        previous_sink = current_sink
        was_reconnected = socket_reconnected
        try:
            result = apply_profile(current_zone, False, server)
        except PresetPending:
            # EasyEffects is still starting and the saved choice is on its way: look again
            # shortly.
            pending_at = time.monotonic() + COALESCE_SECONDS
            next_audit_at = max(next_audit_at, pending_at)
            continue
        except ServerUnavailable as error:
            if selected_engine() == FILTER_CHAIN_ENGINE:
                raise
            # Not answering: still starting, or a killed EasyEffects left its socket behind.
            # The socket it creates next (a new identity) schedules this apply again.
            print(f"speaker-dsp waiting: {error}", flush=True)
            next_audit_at = time.monotonic() + PROFILE_AUDIT_SECONDS
            continue
        current_zone = result.zone
        current_volume = result.volume
        current_sink = result.default_sink
        socket_reconnected = False
        last_apply_at = time.monotonic()
        next_audit_at = last_apply_at + PROFILE_AUDIT_SECONDS
        if result.changes and fast_engine_state() is not None:
            suppress_engine_echo_until = last_apply_at + ENGINE_ECHO_WINDOW_SECONDS
        if (
            current_zone != previous_zone
            or current_sink != previous_sink
            or was_reconnected
        ):
            print_transition(result)


def watch() -> int:
    path = socket_path()
    server = LocalServer(path)
    # Before the first apply, which may wait for EasyEffects or fail and restart the unit:
    # the gain rule needs no speaker engine, so a level WirePlumber restored at login comes
    # down at once, and again on every restart while the controller cannot run.
    hold_gain_ceiling()
    initial = apply_profile(None, False, server)
    print_transition(initial)
    process = subprocess.Popen(
        ("/usr/bin/pactl", "subscribe"),
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
    )
    try:
        return _run_event_loop(process, path, server, initial, _initial_gain_checked=True)
    except KeyboardInterrupt:
        return 0
    finally:
        stop_subscription(process)
