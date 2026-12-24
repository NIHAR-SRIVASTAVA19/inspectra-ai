"""aiortc glue: turns a WebRTC peer connection into calls on a VoiceSession.

  browser mic --RTP--> `consume_audio` -> session.on_audio (16 kHz mono)
  session playback --> `PlaybackTrack.recv` (20 ms Opus-rate frames, silence when idle) --RTP-->
  data channel "events": JSON events to the browser, and {"type": "config", ...} back."""
import asyncio
import json
import logging
import time
from fractions import Fraction
from typing import Any

import av
import numpy as np
from aiortc import MediaStreamTrack, RTCConfiguration, RTCPeerConnection

from app.voice.audio import STT_RATE, int16_to_float
from app.voice.session import CHUNK, OUT_RATE, VoiceSession

log = logging.getLogger(__name__)


class PlaybackTrack(MediaStreamTrack):
    """Outgoing audio: the assistant's speech, or silence when it has nothing to say."""

    kind = "audio"

    def __init__(self, session: VoiceSession) -> None:
        super().__init__()
        self._session = session
        self._start: float | None = None
        self._samples_sent = 0

    async def recv(self) -> av.AudioFrame:
        if self.readyState != "live":
            raise RuntimeError("track ended")
        now = time.time()
        if self._start is None:
            self._start = now
        due = self._start + self._samples_sent / OUT_RATE
        if due > now:
            await asyncio.sleep(due - now)
        pcm = self._session.pop_playback()
        data = pcm if pcm is not None else np.zeros(CHUNK, dtype=np.int16)
        frame = av.AudioFrame.from_ndarray(data.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = OUT_RATE
        frame.pts = self._samples_sent
        frame.time_base = Fraction(1, OUT_RATE)
        self._samples_sent += CHUNK
        return frame


async def consume_audio(track: MediaStreamTrack, session: VoiceSession) -> None:
    """Read the browser's microphone frames until the track ends."""
    resampler = av.AudioResampler(format="s16", layout="mono", rate=STT_RATE)
    try:
        while True:
            frame = await track.recv()
            assert isinstance(frame, av.AudioFrame)
            for out in resampler.resample(frame):
                pcm = out.to_ndarray().reshape(-1)
                session.on_audio(int16_to_float(pcm))
    except Exception as exc:  # MediaStreamError when the browser stops sending
        log.debug("microphone track ended: %s", type(exc).__name__)


class VoiceConnection:
    """One browser <-> server peer connection and its session."""

    def __init__(self, session_id: str, loop: asyncio.AbstractEventLoop) -> None:
        self.session_id = session_id
        # No STUN/TURN: browser and server share a machine/LAN; nothing leaves it (and aiortc's
        # default Google STUN would add ~5 s of gathering and contact an external server).
        self.pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        self.session: VoiceSession | None = None
        self._loop = loop
        self._channel: Any = None
        self._consumer: asyncio.Task[None] | None = None

    def send_event(self, event: dict[str, Any]) -> None:
        """Thread-safe: called from the session's worker thread."""
        def send() -> None:
            channel = self._channel
            if channel is not None and channel.readyState == "open":
                channel.send(json.dumps(event))

        self._loop.call_soon_threadsafe(send)

    def attach(self, session: VoiceSession) -> None:
        self.session = session
        self.pc.addTrack(PlaybackTrack(session))

        @self.pc.on("track")
        def on_track(track: MediaStreamTrack) -> None:
            if track.kind == "audio":
                self._consumer = asyncio.ensure_future(consume_audio(track, session))

        @self.pc.on("datachannel")
        def on_channel(channel: Any) -> None:
            self._channel = channel
            session.emit({"type": "state", "value": session.state})

            @channel.on("message")  # type: ignore[untyped-decorator]
            def on_message(raw: Any) -> None:
                try:
                    message = json.loads(raw)
                except (TypeError, ValueError):
                    return
                if isinstance(message, dict) and message.get("type") == "config":
                    session.configure(message)

    async def close(self) -> None:
        if self.session:
            self.session.close()
        if self._consumer:
            self._consumer.cancel()
        await self.pc.close()
