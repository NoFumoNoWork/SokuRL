"""Opt-in rollout worker for seeded in-match Clear/Typhoon training."""
import argparse
import os

import rollout_worker
from game_runtime.batch import SokuGameBatch
from sokurl_platform.weather_batch import ScheduledWeatherBatch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval-frames", type=int, default=240)
    parser.add_argument("--typhoon-probability", type=float, default=0.5)
    parser.add_argument("--weather-seed", type=int, required=True)
    args = parser.parse_args()
    if os.environ.get("SOKURL_COMPACT_OBSERVATION", "0") != "0":
        parser.error("Scheduled weather requires the existing full observation transport")

    class WeatherGameBatch(ScheduledWeatherBatch, SokuGameBatch):
        def __init__(self, launch_timeout):
            super().__init__(launch_timeout, **vars(args))

    rollout_worker.SokuGameBatch = WeatherGameBatch
    rollout_worker.main()


if __name__ == "__main__":
    main()
