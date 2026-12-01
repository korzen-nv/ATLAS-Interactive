import logging
import os
import sys
import traceback

log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'logs')
os.makedirs(log_dir, exist_ok=True)
crash_log_path = os.path.join(log_dir, 'gui.log')

# when launched via pythonw.exe (no console), sys.stdout/stderr are None; any
# print() or tqdm progress bar would then crash with nowhere to show the error.
# redirect them to a log file instead so the app keeps running silently.
_stdio_redirected_to_log = sys.stdout is None or sys.stderr is None
if _stdio_redirected_to_log:
    log_file = open(crash_log_path, 'a', buffering=1, encoding='utf-8')
    sys.stdout = log_file
    sys.stderr = log_file


def _excepthook(exc_type, exc_value, exc_tb):
    """Make crashes visible: always log them, and pop up a dialog with the
    error if the GUI is up (the no-console/pythonw build otherwise just
    vanishes with the traceback stuck in a log file nobody looks at)."""
    tb_text = ''.join(traceback.format_exception(exc_type, exc_value, exc_tb))

    if _stdio_redirected_to_log:
        print(tb_text, file=sys.stderr)
    else:
        # still have a real console -- also mirror the crash into the log
        # file so it isn't lost once the console window closes
        try:
            with open(crash_log_path, 'a', encoding='utf-8') as f:
                f.write(tb_text + '\n')
        except Exception:
            pass
        print(tb_text, file=sys.stderr)

    try:
        from PySide6.QtWidgets import QApplication, QMessageBox
        if QApplication.instance() is not None:
            box = QMessageBox()
            box.setIcon(QMessageBox.Icon.Critical)
            box.setWindowTitle('ATLAS-Interactive - Unexpected Error')
            box.setText(f'An unexpected error occurred:\n\n{exc_type.__name__}: {exc_value}')
            box.setInformativeText(f'Details have been saved to:\n{crash_log_path}')
            box.setDetailedText(tb_text)
            box.exec()
    except Exception:
        pass


sys.excepthook = _excepthook

# fix for Windows
if 'QT_QPA_PLATFORM_PLUGIN_PATH' not in os.environ:
    os.environ['QT_QPA_PLATFORM_PLUGIN_PATH'] = ''

import signal

signal.signal(signal.SIGINT, signal.SIG_DFL)

from argparse import ArgumentParser

from gui.cutie.utils.palette import NUM_OBJECTS

def get_arguments():
    parser = ArgumentParser()
    """
    Priority 1: If a "images" folder exists in the workspace, we will read from that directory
    Priority 2: If --images is specified, we will copy/resize those images to the workspace
    Priority 3: If --video is specified, we will extract the frames to the workspace (in an "images" folder) and read from there

    In any case, if a "masks" folder exists in the workspace, we will use that to initialize the mask
    That way, you can continue annotation from an interrupted run as long as the same workspace is used.
    """
    parser.add_argument('--backend', choices=['cutie', 'sam2', 'sam3', 'sam31', 'surgslot_sam3'],
                        default=None, help='segmentation/propagation backend')
    parser.add_argument('--surgslot-repo', default=None, help='local SurgSLOT source checkout')
    parser.add_argument('--surgslot-weights', default=None, help='SurgSLOT SAM3 checkpoint override')
    parser.add_argument('--sam31-weights', default=None,
                        help='SAM 3.1 checkpoint override for --backend sam31')
    parser.add_argument('--autoseg-backend', default=None,
                        help='auto-label model for Auto-segment (A): surgnet or a key of '
                             'autoseg_sam31_models (e.g. surgical_sam, vish_sam31)')
    parser.add_argument('--images', help='Folders containing input images.', default=None)
    parser.add_argument('--video', help='Video file readable by OpenCV.', default=None)
    parser.add_argument('--workspace',
                        help='directory for storing buffered images (if needed) and output masks',
                        default=None)
    parser.add_argument('--num_objects',
                        type=int,
                        default=None,
                        help='deprecated: ignored; class count is driven by gui/cutie/utils/palette.py')
    parser.add_argument('--workspace_init_only', action='store_true',
                        help='initialize the workspace and exit')
    parser.add_argument('--no-gl', action='store_true',
                        help='disable OpenGL canvas, use legacy QLabel display')
    parser.add_argument('--internal-size', type=int, default=None,
                        help='override max_internal_size (e.g. 720, 1080)')
    parser.add_argument('--profile', action='store_true',
                        help='enable CUDA step profiler (prints timing every 50 frames)')
    parser.add_argument('--auto-propagate-forward', action='store_true',
                        help='start forward propagation automatically after the GUI opens')
    parser.add_argument('--auto-pause-after', type=float, default=None,
                        help='pause propagation after N seconds while keeping the app open')
    parser.add_argument('--display-skip', type=int, default=None,
                        help='set propagation preview skip count in the GUI at startup')

    args = parser.parse_args()
    return args

if __name__ in "__main__":
    # input arguments
    args = get_arguments()

    # show a loading window immediately, before any of the slow imports below,
    # so there's visible feedback instead of an apparent hang -- torch/model/
    # CUDA startup can take a while, especially on the very first run.
    from PySide6.QtWidgets import QApplication, QSplashScreen
    from PySide6.QtGui import QPixmap, QColor
    from PySide6.QtCore import Qt

    app = QApplication(sys.argv)

    splash_pixmap = QPixmap(420, 160)
    splash_pixmap.fill(QColor('#2b2b2b'))
    splash = QSplashScreen(splash_pixmap)

    def set_status(message):
        if message is None:
            splash.close()
        else:
            splash.showMessage(message, Qt.AlignmentFlag.AlignCenter, QColor('white'))
        app.processEvents()

    splash.show()
    set_status('Starting ATLAS-Interactive...')

    # perform slow imports after showing the splash
    import torch
    from omegaconf import open_dict
    from hydra import compose, initialize
    import qdarktheme
    from gui.main_controller import MainController
    from gui.source_dialog import prompt_for_source

    # logging
    log = logging.getLogger()

    qdarktheme.setup_theme("auto")

    # no source given on the command line: ask interactively instead of crashing
    if args.video is None and args.images is None and args.workspace is None:
        splash.close()
        source = prompt_for_source()
        if source is None:
            sys.exit(0)
        args.video = source.get('video')
        args.images = source.get('images')
        splash.show()
        set_status('Starting ATLAS-Interactive...')

    # getting hydra's config without using its decorator
    initialize(version_base='1.3.2', config_path="gui/cutie/config", job_name="gui")
    cfg = compose(config_name="gui_config")

    # general setup
    torch.set_grad_enabled(False)
    if torch.cuda.is_available():
        device = 'cuda'
    elif torch.backends.mps.is_available():
        device = 'mps'
    else:
        device = 'cpu'
    
    args.device = device
    log.info(f'Using device: {device}')

    # merge arguments into config
    args = vars(args)
    for key in ('backend', 'surgslot_repo', 'surgslot_weights', 'autoseg_backend',
                'sam31_weights'):
        value = args.pop(key, None)
        if value is not None:
            with open_dict(cfg):
                cfg[key] = value
    # --no-gl flag overrides use_gl_canvas config
    if args.pop('no_gl', False):
        with open_dict(cfg):
            cfg['use_gl_canvas'] = False
    # --internal-size overrides max_internal_size config
    internal_size = args.pop('internal_size', None)
    if internal_size is not None:
        with open_dict(cfg):
            cfg['max_internal_size'] = internal_size
    # --profile enables CUDA step profiler
    profile = args.pop('profile', False)
    if profile:
        with open_dict(cfg):
            cfg['profile'] = True
    deprecated_num_objects = args.pop('num_objects', None)
    if deprecated_num_objects is not None:
        log.warning('--num_objects=%s ignored; class count now comes from palette.py (%s classes).',
                    deprecated_num_objects, NUM_OBJECTS)
    with open_dict(cfg):
        cfg['num_objects'] = NUM_OBJECTS
        for k, v in args.items():
            assert k not in cfg, f'Argument {k} already exists in config'
            cfg[k] = v

    # start everything
    ex = MainController(cfg, status_callback=set_status)
    if 'workspace_init_only' in cfg and cfg['workspace_init_only']:
        sys.exit(0)
    else:
        sys.exit(app.exec())
