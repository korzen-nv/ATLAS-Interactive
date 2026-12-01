"""Manual edit policy. Propagation and saved-version navigation bypass this policy."""
from functools import wraps
import numpy as np


def protect_locked_pixels(previous, proposed, locked):
    result = proposed.copy()
    if locked:
        protected = np.isin(previous, list(locked)) | np.isin(proposed, list(locked))
        result[protected] = previous[protected]
    return result


def manual_edit(targeted=False):
    """Scope lock enforcement to one desktop edit, including intermediate previews/saves."""
    def decorate(method):
        @wraps(method)
        def wrapped(self, *args, **kwargs):
            if self.propagating or getattr(self, '_propagation_running', False):
                return
            if targeted and self.curr_object in self.locked_classes:
                self.gui.text(f'Class {self.curr_object} is locked for manual editing.')
                return
            if getattr(self, '_manual_base', None) is not None:
                return method(self, *args, **kwargs)
            self._manual_base = (self.curr_ti, self.curr_mask.copy())
            try:
                result = method(self, *args, **kwargs)
                self._enforce_manual_locks()
                names = method.__code__.co_varnames[1:method.__code__.co_argcount]
                details = dict(zip(names, args))
                details.update(kwargs)
                self.history.log(method.__name__, frame=self.curr_ti, object=self.curr_object,
                                 details=details)
                return result
            finally:
                self._manual_base = None
        return wrapped
    return decorate


def propagation_session(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        self._propagation_running = True
        self.gui.load_source_button.setEnabled(False)
        self.gui.class_power_panel.setEnabled(False)
        try:
            return method(self, *args, **kwargs)
        finally:
            self._propagation_running = False
            self.propagating = False
            self.gui.pause_propagation()
    return wrapped
