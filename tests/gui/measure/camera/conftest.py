"""Test configuration for viperleed.tests.gui.measure.camera.

Fixtures
--------
escaped_errors
    Exceptions that were not handled in a Qt slot.
fake_camera
    The simulated camera seen by the fake IDS peak SDK.
ids_module
    The idscamera module, imported with a fake IDS peak SDK.
imaging_source_module
    The imagingsource module, imported with a fake driver.
ids_settings (factory)
    Return the path to a settings file for the fake camera.
make_ids (factory)
    Return an IDS camera and a list of the errors it reports.
qapp
    A QApplication.
wait_until (factory)
    Process Qt events until a condition is fulfilled.
"""

__authors__ = (
    'Florian Dörr (@FlorianDoerr)',
    )
__copyright__ = 'Copyright (c) 2019-2026 ViPErLEED developers'
__created__ = '2026-12-23'
__license__ = 'GPLv3+'

from configparser import ConfigParser
from importlib import import_module
import os
import sys
import time
from types import ModuleType

from PyQt5 import QtWidgets as qtw
from pytest_cases import fixture

from viperleed.gui.measure import camera as camera_package
from viperleed.gui.measure.camera.abc import CameraABC
from viperleed.gui.measure.constants import DEFAULTS
from viperleed.gui.measure.constants import SRC_ALIASES_PATH

from .fake_ids_peak import DEVICE_NAME
from .fake_ids_peak import FakeCamera
from .fake_ids_peak import make_fake_sdk


_IDS_MODULE = 'viperleed.gui.measure.camera.idscamera'
_IS_MODULE = 'viperleed.gui.measure.camera.imagingsource'
_IS_DRIVER = 'viperleed.gui.measure.camera.drivers.imagingsource'


@fixture(name='qapp', scope='session')
def fixture_qapp():
    """Return a QApplication that does not need a display."""
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    return qtw.QApplication.instance() or qtw.QApplication(['viperleed-test'])


@fixture(name='escaped_errors')
def fixture_escaped_errors(monkeypatch):
    """Collect unhandled exceptions, which would abort the application."""
    escaped = []
    monkeypatch.setattr(sys, 'excepthook',
                        lambda _, exc, __: escaped.append(exc))
    yield escaped
    assert not escaped


@fixture(name='fake_camera')
def fixture_fake_camera():
    """Return the camera that is connected to the fake SDK."""
    return FakeCamera()


@fixture(name='ids_module')
def fixture_ids_module(fake_camera, monkeypatch, mocker):
    """Import idscamera with a fake SDK. Undo everything at the end."""
    mocker.patch.dict('sys.modules', make_fake_sdk(fake_camera))
    sys.modules.pop(_IDS_MODULE, None)  # Restored by mocker

    # The next line ensures that also the attribute that is
    # set in the package when importing is removed at the end
    monkeypatch.setattr(camera_package, 'idscamera', None, raising=False)
    mocker.patch('atexit.register')     # It closes the SDK
    return import_module(_IDS_MODULE)


@fixture(name='imaging_source_module')
def fixture_imaging_source_module(monkeypatch, mocker):
    """Import imagingsource with a fake driver that finds no camera."""
    driver = ModuleType(_IS_DRIVER)
    driver.__path__ = []
    driver.FrameReadyCallbackType = lambda func: func
    driver.ImagingSourceError = type('ImagingSourceError', (Exception,), {})
    driver.ISCamera = mocker.MagicMock()
    driver.SinkFormat = mocker.MagicMock()
    mocker.patch.dict('sys.modules', {_IS_DRIVER: driver})
    for name in (_IS_MODULE, f'{_IS_MODULE}calibration'):
        sys.modules.pop(name, None)
        monkeypatch.setattr(camera_package, name.rpartition('.')[-1], None,
                            raising=False)
    # Imaging Source cameras extend this list, which belongs to CameraABC
    monkeypatch.setattr(CameraABC, 'hardware_supported_features', [])
    return import_module(_IS_MODULE)


@fixture(name='ids_settings')
def fixture_ids_settings(tmp_path):
    """Return a factory of settings files."""
    def _make(**options):
        config = ConfigParser(comment_prefixes='/', allow_no_value=True)
        config.read(DEFAULTS / '_idscamera.ini', encoding='utf-8')
        options = {'device_name': DEVICE_NAME, 'roi': 'None', **options}
        for option, value in options.items():
            section = ('measurement_settings'
                       if option in {'exposure', 'gain', 'n_frames'}
                       else 'camera_settings')
            config[section][option] = str(value)
        path = tmp_path / 'ids_camera.ini'
        with path.open('w', encoding='utf-8') as file:
            config.write(file)
        return path
    return _make


@fixture(name='make_ids')
# pylint: disable-next=unused-argument  # escaped_errors checks at the end
def fixture_make_ids(ids_module, ids_settings, qapp, escaped_errors, mocker):
    """Return a factory of IDS cameras."""
    # Do not read the aliases of the current user
    mocker.patch('viperleed.gui.measure.classes.settings.get_aliases_path',
                 return_value=SRC_ALIASES_PATH)
    cameras = []

    def _make(**options):
        errors = []

        def _store_error(error):
            if not CameraABC.is_bad_pixels_error(error):
                errors.append(error)

        camera = ids_module.IDS(settings=ids_settings(**options))
        camera.error_occurred.connect(_store_error)
        camera._report_delayed_errors()
        cameras.append(camera)
        return camera, errors

    yield _make
    for camera in cameras:
        camera.disconnect_()
        # Destroying a running thread aborts the interpreter. Do not
        # rely on the camera for this, as it may be what does not work.
        for thread in (camera._CameraABC__process_thread,
                       camera._live_thread):
            if thread:
                thread.quit()
                thread.wait(5000)
    qapp.processEvents()


@fixture(name='wait_until')
def fixture_wait_until(qapp):
    """Return a function that processes events until something happens."""
    def _wait(condition, timeout=5):
        end = time.monotonic() + timeout
        while not condition():
            assert time.monotonic() < end, 'Condition not fulfilled in time'
            qapp.processEvents()
            time.sleep(0.002)
    return _wait
