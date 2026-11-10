"""Seeded weather changes over the existing paused-frame Bridge commands."""
import random

from sokurl_platform.batch import EngineBatch
from sokurl_platform.bridge_shared import WEATHER_CLEAR, WEATHER_TYPHOON


class ScheduledWeatherBatch(EngineBatch):
    def __init__(self, launch_timeout, *, interval_frames, typhoon_probability, weather_seed):
        super().__init__(launch_timeout)
        if type(interval_frames) is not int or interval_frames < 1 or not 0 <= typhoon_probability <= 1:
            raise ValueError("Positive weather interval and probability in [0, 1] required")
        self.interval_frames = interval_frames
        self.typhoon_probability = typhoon_probability
        self.weather_seed = weather_seed
        self.weather_rngs = {}
        self.slot_weather = {}

    def _set_weather(self, slot, weather):
        client = self.clients[slot]
        sequence = client.set_fixed_weather(weather)
        ack = client.wait_for_ack(sequence, self.launch_timeout)
        invalidated = ack.result_name == "CHECKPOINT_INVALIDATED" and not ack.checkpoint_valid
        if ack.ack_seq != sequence or (ack.result_name != "COMPLETE" and not invalidated):
            raise RuntimeError(f"Slot {slot}: weather command failed: {ack.result_name}")
        self.slot_weather[slot] = weather

    def reset_slots(self, seeds):
        if self.fixed_weather != "clear" or self.recording_enabled:
            raise ValueError("Scheduled weather requires a Clear baseline and recording OFF")
        for slot in seeds:
            if slot in self.clients and self.slot_weather.get(slot) == WEATHER_TYPHOON:
                self._set_weather(slot, WEATHER_CLEAR)
        states = super().reset_slots(seeds)
        for slot, seed in seeds.items():
            snapshot = self.clients[slot].snapshot()
            if snapshot.game_frame != 0 or snapshot.latest.activeWeather != WEATHER_CLEAR:
                raise RuntimeError(f"Slot {slot}: reset did not restore Clear at frame zero")
            self.slot_weather[slot] = WEATHER_CLEAR
            self.weather_rngs[slot] = random.Random(f"{self.weather_seed}:{seed}:{slot}")
        return states

    def step(self, actions):
        if actions and set(actions) <= self.active:
            for slot in actions:
                frame = self.frames[slot]
                if frame and frame % self.interval_frames == 0:
                    weather = (WEATHER_TYPHOON if self.weather_rngs[slot].random() < self.typhoon_probability
                               else WEATHER_CLEAR)
                    if weather != self.slot_weather[slot]:
                        self._set_weather(slot, weather)
        return super().step(actions)

    def _observe(self, slot, raw, dropped, *, snapshot_validated=False):
        expected = self.slot_weather.get(slot, WEATHER_CLEAR)
        if raw.activeWeather != expected:
            raise RuntimeError(f"Slot {slot}: expected weather {expected}, got {raw.activeWeather}")
        return super()._observe(slot, raw, dropped, snapshot_validated=snapshot_validated)

    def save_branch(self, slot):
        raise NotImplementedError("Branch checkpoints do not store the weather RNG")
