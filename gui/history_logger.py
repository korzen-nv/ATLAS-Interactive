"""Append-only desktop annotation history, independent of legacy history files."""
import json
import logging
import os
from datetime import datetime, timezone


class HistoryLogger:
    def __init__(self, workspace, on_error=None):
        self.path = os.path.join(workspace, 'history.jsonl')
        self.on_error = on_error

    def log(self, event, **fields):
        record = dict(timestamp=datetime.now(timezone.utc).isoformat(), event=event, **fields)
        try:
            with open(self.path, 'a', encoding='utf-8') as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + '\n')
            return True
        except (OSError, TypeError, ValueError) as error:
            message = f'History logging failed: {error}'
            logging.getLogger(__name__).warning(message)
            if self.on_error is not None:
                self.on_error(message)
            return False
