import time
from collections import Counter, deque

class PlateStabilizer:
    def __init__(self, window_size=12, min_votes=7, cooldown_sec=10):
        self.window = deque(maxlen=window_size)
        self.last_logged_plate = None
        self.last_logged_time = 0
        self.min_votes = min_votes
        self.cooldown_sec = cooldown_sec

    def update(self, plate_text):
        if not plate_text:
            return None
        
        self.window.append(plate_text)

        counts = Counter(self.window)
        plate, votes = counts.most_common(1)[0]

        if votes < self.min_votes:
            return None
        
        now = time.time()

        if plate == self.last_logged_plate and (now - self.last_logged_time) < self.cooldown_sec:
            return None
        
        self.last_logged_plate = plate
        self.last_logged_time = now
        self.window.clear()

        return plate