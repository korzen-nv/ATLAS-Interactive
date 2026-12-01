"""Release source-specific generators and frame-loader workers."""


def close_video_state(state, seen=None):
    seen = set() if seen is None else seen
    if not isinstance(state, dict) or id(state) in seen:
        return
    seen.add(id(state))
    images = state.get('images')
    from gui.backends.virtual_frames import VirtualFrameProxy
    while isinstance(images, VirtualFrameProxy):
        images = images._real
    if images is not None:
        close = getattr(images, 'close', None)
        if callable(close):
            close()
        else:
            thread = getattr(images, 'thread', None)
            if thread is not None:
                # SAM's async image loader checks exception at each frame;
                # stop its loop before joining instead of decoding the rest.
                if thread.is_alive() and hasattr(images, 'exception'):
                    images.exception = RuntimeError('Source was closed')
                thread.join()
    # SAM's text-prompt state can hold nested tracker states.
    for value in state.values():
        if isinstance(value, dict):
            close_video_state(value, seen)


def close_sam_backend(backend):
    generator = getattr(backend, '_propagation_gen', None)
    if generator is not None:
        generator.close()
    backend._propagation_gen = None
    for name in ('_state', '_vg_state'):
        close_video_state(getattr(backend, name, None))
        if hasattr(backend, name):
            setattr(backend, name, None)
