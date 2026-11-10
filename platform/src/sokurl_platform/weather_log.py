"""Lossless frame-counted weather intervals over existing batch observations."""
import json
from pathlib import Path


def logged_weather_batch(base, directory):
    class WeatherLoggedBatch(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.weather_segments = {}
            destination = Path(directory)
            destination.mkdir(parents=True, exist_ok=True)
            self.weather_stream = (destination / "weather.jsonl").open("x", encoding="utf-8", buffering=1)

        def _write_weather(self, row):
            self.weather_stream.write(json.dumps(row, allow_nan=False) + chr(10))

        def _observe(self, slot, raw, dropped, **kwargs):
            result = super()._observe(slot, raw, dropped, **kwargs)
            frame = int(raw.frameId)
            segment = int(raw.segmentId)
            pair = int(raw.activeWeather), int(raw.displayedWeather)
            previous = self.weather_segments.get(slot)
            pid = self.processes[slot].pid
            if previous is not None and (previous["pid"], previous["segment"]) != (pid, segment):
                self._write_weather(dict(previous, kind="SEGMENT_END", reason="reset", end_frame_exclusive=previous["last_frame"] + 1))
                previous = None
            if previous is None:
                previous = dict(slot=slot, segment=segment, pid=pid,
                                world_seed=int(raw.randomSeed), first_frame=frame, last_frame=frame,
                                interval_start=frame, active=pair[0], displayed=pair[1],
                                sampled_frames=0, active_frames={}, hp=[int(raw.p1.hp), int(raw.p2.hp)])
                self.weather_segments[slot] = previous
                self._write_weather(dict(previous, kind="SEGMENT_START"))
            elif frame > previous["last_frame"]:
                if frame != previous["last_frame"] + 1:
                    raise RuntimeError("Weather recorder missed a native frame")
                if pair != (previous["active"], previous["displayed"]):
                    self._write_weather(dict(previous, kind="WEATHER_INTERVAL",
                                             end_frame_exclusive=frame))
                    previous.update(interval_start=frame, active=pair[0], displayed=pair[1])
                previous["sampled_frames"] += 1
                key = str(pair[0])
                previous["active_frames"][key] = previous["active_frames"].get(key, 0) + 1
                previous["last_frame"] = frame
                previous["hp"] = [int(raw.p1.hp), int(raw.p2.hp)]
            elif frame != previous["last_frame"]:
                raise RuntimeError("Weather frame moved backward within a segment")
            if result.ended:
                self._write_weather(dict(previous, kind="SEGMENT_END", reason="terminal",
                                         end_frame_exclusive=frame + 1))
                self.weather_segments.pop(slot)
            return result

        def restore_branch(self, payload):
            for row in self.weather_segments.values():
                self._write_weather(dict(row, kind="SEGMENT_END", reason="branch_restore",
                                         end_frame_exclusive=row["last_frame"] + 1))
            self.weather_segments.clear()
            return super().restore_branch(payload)

        def close(self):
            try:
                super().close()
            finally:
                if not self.weather_stream.closed:
                    for row in self.weather_segments.values():
                        self._write_weather(dict(row, kind="SEGMENT_END", reason="closed", end_frame_exclusive=row["last_frame"] + 1))
                    self.weather_segments.clear()
                    self.weather_stream.close()

    return WeatherLoggedBatch
