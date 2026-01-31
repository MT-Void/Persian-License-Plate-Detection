import os
import json
import time
import datetime
import glob


class PlateLogger:
    """
    Append-only JSON Lines logger.
    Safe for 24/7 operation.
    One file per day.
    """

    def __init__(self, log_dir="logs"):
        self.log_dir = log_dir
        os.makedirs(self.log_dir, exist_ok=True)
        self._current_date = None
        self._file = None

    def _open_file_if_needed(self):
        today = datetime.date.today().isoformat()
        if self._current_date != today or self._file is None:
            if self._file:
                self._file.flush()
                self._file.close()

            self._current_date = today
            path = os.path.join(self.log_dir, f"plates_{today}.jsonl")
            self._file = open(path, "a", encoding="utf-8")

    def add_plate(self, plate_text, timestamp=None, event="plate_seen", extra=None):
        """
        Log a plate event.
        """
        if not plate_text:
            return

        self._open_file_if_needed()
        self.cleanup_old_logs(keep_days=180)

        if timestamp is None:
            now = time.time()
            timestamp = datetime.datetime.fromtimestamp(now).isoformat(timespec="seconds")
        else:
            now = time.time()

        record = {
            "ts": timestamp,
            "epoch": now,
            "event": event,
            "plate": plate_text,
        }

        if extra:
            record["extra"] = extra

        self._file.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._file.flush()

    def cleanup_old_logs(self, keep_days=180):
        now = time.time()
        cutoff = now - keep_days * 86400    # days to seconds

        for path in glob.glob(os.path.join(self.log_dir, "plates_*.jsonl")):
            try:
                if os.path.getmtime(path) < cutoff:
                    os.remove(path)
            except Exception as e:
                print("Log cleanup failed for", path, e)

    def close(self):
        """
        Safe cleanup.
        """
        if self._file:
            self._file.flush()
            self._file.close()
            self._file = None
