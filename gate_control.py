import time
import os
from collections import defaultdict








def load_authorized_plates(path="authorized_plates.txt"):
    plates = set()
    if not os.path.exists(path):
        return plates
        
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            p = line.strip()
            if p:
                plates.add(p)

    return plates


class GateController:
    def __init__(self, authorized_plates, match_frames_threshold=10, open_cooldown_seconds=20, on_open=None):
        """
        authorized_plates: set/list of normalized plate strings
        match_frames_threshold: how many consecutive frames we must see the plate
        open_cooldown_seconds: minimum time between openings for the same plate
        """
        self.authorized_plates = set(authorized_plates)
        self.match_frames_threshold = match_frames_threshold
        self.open_cooldown_seconds = open_cooldown_seconds

        self.current_plate = None
        self.same_plate_count = 0
        self.last_open_time = defaultdict(float)
        self.on_open = on_open

    def update(self, plate_text: str) -> None:
        """
        Call this once per frame with the *displayed* plate text.
        Handles debouncing + cooldown.
        """
        if not plate_text:
            self.current_plate = None
            self.same_plate_count = 0
            return

        normalized = self.normalized_plate(plate_text)

        if normalized == self.current_plate:
            self.same_plate_count += 1
        else:
            self.current_plate = normalized
            self.same_plate_count = 1

        if (
            normalized in self.authorized_plates
            and self.same_plate_count >= self.match_frames_threshold
        ):
            now = time.time()
            last = self.last_open_time[normalized]
            if now - last > self.open_cooldown_seconds:
                self._open_gate(normalized)
                self.last_open_time[normalized] = now


    # -------------
    # Helpers
    # -------------

    def normalized_plate(self, text: str) -> str:
        """
        If you need to strip spaces, convert to Persian, etc, do it here.
        For now, just return as-is.
        """
        return text.strip()

    def _open_gate(self, plate: str) -> None:
        """
        Call the hardware here.
        For now, just print. Replace with GPIO / USB relay code.
        """
        if self.on_open:
            self.on_open(plate)
        else:
            print(f">>> OPEN GATE for plate: {plate}")
        # TODO: implement real relay trigger here
        # e.g. toggle GPIO for 0.5s on a Raspberry Pi
