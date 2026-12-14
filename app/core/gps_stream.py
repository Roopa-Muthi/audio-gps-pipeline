"""
Simulated GPS stream.

Swap this module out later for a real GPS/NMEA reader (e.g. pynmea2 over
serial, or a phone's location API bridged over MQTT) without touching
anything downstream — it only needs to keep yielding {"lat","lon","ts"}.
"""
import asyncio
import random
import time
from app.config import settings

# Start near Hyderabad and random-walk from there
_START_LAT, _START_LON = 17.3850, 78.4867


class GPSStream:
    def __init__(self, hz: float = settings.GPS_POLL_HZ):
        self.interval = 1.0 / hz
        self._lat, self._lon = _START_LAT, _START_LON
        self._running = True

    def stop(self):
        self._running = False

    async def stream(self):
        while self._running:
            # small random walk to look like real movement
            self._lat += random.uniform(-0.0002, 0.0002)
            self._lon += random.uniform(-0.0002, 0.0002)
            yield {
                "lat": round(self._lat, 6),
                "lon": round(self._lon, 6),
                "ts": time.time(),
            }
            await asyncio.sleep(self.interval)
