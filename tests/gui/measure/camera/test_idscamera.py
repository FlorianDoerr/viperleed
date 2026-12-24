"""Tests for module idscamera of viperleed.gui.measure.camera.

All tests use the fake IDS peak SDK defined in fake_ids_peak.
"""

__authors__ = (
    'Florian Dörr (@FlorianDoerr)',
    )
__copyright__ = 'Copyright (c) 2019-2026 ViPErLEED developers'
__created__ = '2026-12-23'
__license__ = 'GPLv3+'

from copy import deepcopy
from functools import partial
import threading
import time

import numpy as np
from PyQt5 import QtCore as qtc
import pytest
from pytest_cases import parametrize

from viperleed.gui.measure.camera.abc import CameraErrors
from viperleed.gui.measure.camera.badpixels import BadPixelsFinder
from viperleed.gui.measure.classes.abc import DeviceABCErrors
from viperleed.gui.measure.classes.abc import QObjectSettingsErrors
from viperleed.gui.measure.classes.abc import SettingsInfo
from viperleed.gui.measure.constants import DEFAULTS
from viperleed.gui.measure.uimeasurement import Measure
from viperleed.gui.measure.widgets.cameraviewer import CameraViewer
from viperleed.gui.measure.widgets.collapsibleviews import (
    CollapsibleCameraView,
    )

from .fake_ids_peak import DEVICE_NAME

# pylint: disable=protected-access

# The fake SDK complains rather than wait forever. Should
# this not be enough, do not block all the other tests.
pytestmark = pytest.mark.timeout(60)

_VIEWS = 'viperleed.gui.measure.widgets.collapsibleviews'

# The code of idscamera.IDSErrors.DRIVER_ERROR. The
# module can be imported only with the fake SDK.
DRIVER_ERROR = 250


def codes(errors):
    """Return only the codes of errors."""
    return [code for code, _ in errors]


class TestTriggeredMode:
    """Tests for acquiring frames in triggered mode."""

    @pytest.fixture(name='make_triggered')
    def fixture_make_triggered(self, make_ids, ids_module, monkeypatch):
        """Return a factory of cameras that are ready to be triggered."""
        monkeypatch.setattr(ids_module, '_TRIGGER_TIMEOUT', 100,
                            raising=False)

        def _make(**options):
            camera, errors = make_ids(mode='triggered', **options)
            images, frames = [], []
            camera.frame_ready.connect(frames.append)
            camera.image_processed.connect(images.append)
            camera.start()
            return camera, errors, frames, images
        return _make

    @parametrize(n_frames=(1, 3, 4, 10))
    def test_averages_frames(self, n_frames, make_triggered, fake_camera,
                             wait_until):
        """Check that all frames arrive, and that they are averaged."""
        camera, errors, frames, images = make_triggered(n_frames=n_frames)
        assert camera.trigger_now()
        wait_until(lambda: images)

        # Pixels of the i-th frame are equal to i, shifted by 4 bits
        assert [f.max() >> 4 for f in frames] == list(range(1, n_frames + 1))
        average = 16 * (n_frames + 1) / 2
        assert (images[0] == int(average)).all()
        assert not errors
        assert not camera.busy
        assert not fake_camera.n_no_buffer
        assert not fake_camera['TLParamsLocked']

    def test_buffer_is_free_when_emitting(self, make_ids, fake_camera):
        """Check that no resource is in use when a frame is delivered."""
        camera, _ = make_ids(mode='triggered')
        state = []
        camera.frame_ready.connect(lambda _: state.append(
            (fake_camera.stream.n_queued, fake_camera['TLParamsLocked'])
            ))
        camera.start()
        n_buffers = fake_camera.stream.n_queued
        camera.trigger_now()
        assert state == [(n_buffers, 0)]

    @parametrize(n_lost=(1, 3))
    def test_lost_frame(self, n_lost, make_triggered, fake_camera,
                        wait_until, qapp):
        """Check that a frame that does not arrive is reported once."""
        camera, errors, *_ = make_triggered(n_frames=4)
        stopped = []
        camera.stopped.connect(lambda: stopped.append(True))
        fake_camera.lost_frames.add(n_lost)
        camera.trigger_now()
        qapp.processEvents()
        assert codes(errors) == [CameraErrors.TIMEOUT.code]
        assert not fake_camera['TLParamsLocked']
        assert not fake_camera.acquiring
        # It is not done acquiring: 'not busy' means the image is there
        assert camera.busy
        # There is no need for CameraABC to report the same again later
        assert not camera._CameraABC__timeout.isActive()

        # It must be possible to stop and to use the camera again
        camera.stop()
        wait_until(lambda: stopped)
        assert not camera.busy
        wait_until(camera._CameraABC__process_thread.isFinished)
        camera.start()
        images = []
        camera.image_processed.connect(images.append)
        camera.trigger_now()
        wait_until(lambda: images)
        assert len(errors) == 1

    def test_error_code(self, ids_module):
        """Check that errors cannot be mistaken for those of CameraABC."""
        assert ids_module.IDSErrors.DRIVER_ERROR.code == DRIVER_ERROR
        assert DRIVER_ERROR not in CameraErrors.as_dict()

    def test_sdk_error(self, make_ids, fake_camera):
        """Check that SDK errors are reported when triggering."""
        camera, errors = make_ids(mode='triggered', n_frames=4)
        frames = []

        def _unplug(frame):
            frames.append(frame)
            fake_camera.unplugged = True

        camera.frame_ready.connect(_unplug)
        camera.start()
        camera.trigger_now()
        assert len(frames) == 1
        assert set(codes(errors)) == {DRIVER_ERROR}
        assert 'acquiring a frame: Device lost' in errors[-1][1]

    def test_incomplete_frames(self, make_triggered, fake_camera, wait_until):
        """Check that damaged frames are acquired again."""
        fake_camera.incomplete_frames = {1, 3, 4}
        camera, errors, frames, images = make_triggered(n_frames=3)
        assert camera.trigger_now()
        wait_until(lambda: images)
        assert [f[0, 0] >> 4 for f in frames] == [2, 5, 6]
        assert not errors

    def test_only_incomplete_frames(self, make_triggered, fake_camera,
                                    wait_until):
        """Check that we do not try forever to get a good frame."""
        fake_camera.incomplete_frames = range(2, 1_000_000)
        camera, errors, frames, _ = make_triggered(n_frames=3)
        camera.trigger_now()
        assert len(frames) == 1
        assert codes(errors) == [DRIVER_ERROR]
        assert 'incomplete' in errors[0][1]
        camera.stop()
        wait_until(lambda: not camera.is_running)


class TestLiveMode:
    """Tests for the continuous acquisition of frames."""

    @pytest.fixture(name='make_live')
    def fixture_make_live(self, make_ids, ids_module, monkeypatch):
        """Return a factory of running cameras."""
        def _make(timeout=50, **options):
            monkeypatch.setattr(ids_module, '_LIVE_TIMEOUT', timeout,
                                raising=False)
            camera, errors = make_ids(mode='live',
                                      **{'exposure': 10, **options})
            frames = []
            camera.frame_ready.connect(frames.append)
            camera.start()
            return camera, errors, frames
        return _make

    def test_frames_after_timeout(self, make_live, fake_camera, wait_until):
        """Check that a missing frame does not end the live view."""
        fake_camera.live_period = 0.15   # Longer than the timeout
        _, errors, frames = make_live()
        wait_until(lambda: len(frames) >= 3)
        assert fake_camera.stream.n_timeouts
        assert not errors

    def test_timeout_scales_with_exposure(self, make_live, fake_camera,
                                          wait_until):
        """Check that long exposures do not cause timeouts."""
        _, errors, frames = make_live(timeout=0, exposure=300)
        wait_until(lambda: len(frames) >= 2)
        assert not fake_camera.stream.n_timeouts
        assert not errors

    def test_incomplete_frames(self, make_live, fake_camera, wait_until):
        """Check that damaged frames are not shown."""
        fake_camera.incomplete_frames = {1, 3, 4}
        _, errors, frames = make_live()
        wait_until(lambda: len(frames) >= 3)
        assert [f[0, 0] >> 4 for f in frames[:3]] == [2, 5, 6]
        assert not errors

    def test_lost_camera(self, make_live, fake_camera, wait_until):
        """Check that a camera that sends no more frames is reported."""
        camera, errors, frames = make_live()
        wait_until(lambda: frames)
        fake_camera.sends_frames = False
        wait_until(lambda: errors)
        time.sleep(0.2)
        assert codes(errors) == [CameraErrors.TIMEOUT.code]
        assert not camera.is_running
        assert not camera.connected

    def test_sdk_error(self, make_live, fake_camera, wait_until):
        """Check that errors in the thread are reported by the camera."""
        camera, errors, frames = make_live()
        wait_until(lambda: frames)
        fake_camera.unplugged = True
        wait_until(lambda: errors)
        assert codes(errors) == [DRIVER_ERROR]
        assert 'Device lost' in errors[0][1]
        assert not camera.is_running
        assert not camera.connected
        assert not fake_camera.open_device()

        # Plug it in again
        fake_camera.unplugged = False
        errors.clear()
        frames.clear()
        camera.connect_()
        camera.start()
        wait_until(lambda: frames)
        assert not errors

    def test_unexpected_error(self, make_live, wait_until, monkeypatch):
        """Check that also non-SDK errors do not escape the thread."""
        camera, errors, frames = make_live()
        wait_until(lambda: frames)
        monkeypatch.setattr(camera, '_process_ids_mono12_buffer',
                            lambda _: 1 / 0)
        wait_until(lambda: errors)
        assert codes(errors) == [DRIVER_ERROR]

    @parametrize(wait_before_stop=(0, 0.1))
    def test_stop_interrupts_waiting(self, wait_before_stop, make_live,
                                     fake_camera, wait_until):
        """Check that stopping does not wait for the next frame."""
        fake_camera.live_period = 20
        camera, errors, frames = make_live(timeout=10_000)
        time.sleep(wait_before_stop)
        begin = time.monotonic()
        assert camera.stop()
        assert time.monotonic() - begin < 1
        assert not camera.is_running

        # Make sure it can be used again
        fake_camera.live_period = None
        camera.start()
        wait_until(lambda: len(frames) >= 2)
        assert not errors

    def test_other_trigger_selected(self, make_live, fake_camera,
                                    wait_until):
        """Check that the settings of another program do no harm."""
        fake_camera.nodes['TriggerMode'].value = 'On'
        fake_camera.nodes['TriggerSelector'].value = 'ExposureEnd'
        camera, errors, frames = make_live(exposure=20)
        assert fake_camera['AcquisitionFrameRate'] > 45  # Default is 25
        wait_until(lambda: len(frames) >= 2)

        # Also if this happens later on
        camera.stop()
        fake_camera.nodes['TriggerMode'].value = 'On'
        fake_camera.nodes['TriggerSelector'].value = 'ExposureEnd'
        camera.start()
        frames.clear()
        wait_until(lambda: len(frames) >= 2)
        assert not errors

    @parametrize(exposure=(20, 700))
    @parametrize(action=('restart', 'start', 'reset_roi', 'set_settings'))
    # pylint: disable-next=too-many-arguments
    def test_waits_for_last_image(self, action, exposure, make_live,
                                  fake_camera, wait_until):
        """Check that settings are changed only after acquisition is over."""
        camera, errors, frames = make_live(exposure=exposure,
                                           roi='(16, 8, 320, 240)')
        viewer = CameraViewer(camera, stop_on_close=False, roi_visible=False)
        wait_until(lambda: frames)
        if action == 'reset_roi':
            viewer._CameraViewer__reset_roi()
        elif action == 'set_settings':
            settings = deepcopy(camera.settings)
            settings['camera_settings']['roi'] = str((0, 0, 640, 480))
            camera.set_settings(settings)
        elif action == 'restart':
            camera.stop()
        if action != 'reset_roi':  # Has started already
            camera.start()
        assert not errors
        assert camera.is_running
        full_size = action in ('reset_roi', 'set_settings')
        assert fake_camera['Width'] == (640 if full_size else 320)
        frames.clear()
        wait_until(lambda: frames)
        assert not errors

    def test_does_not_stop(self, make_live, fake_camera, wait_until,
                           ids_module, monkeypatch):
        """Check that we do not wait forever for a camera to stop."""
        monkeypatch.setattr(ids_module, '_STOP_TIMEOUT', 50)
        camera, errors, frames = make_live()
        wait_until(lambda: frames)
        monkeypatch.setattr(type(fake_camera), 'is_acquiring', True)
        camera.start()
        assert codes(errors) == [DRIVER_ERROR]
        assert 'AcquisitionStop is not done' in errors[0][1]
        assert not camera.is_running

    def test_trigger_after_live(self, make_live, wait_until):
        """Check that interrupting the live mode does not affect triggers."""
        camera, errors, frames = make_live()
        wait_until(lambda: frames)
        # Another request to be sure that one is left when triggering
        camera.datastream.KillWait()
        camera.stop()
        camera.settings['camera_settings']['mode'] = 'triggered'
        camera.set_mode()
        camera.start()
        frames.clear()
        assert camera.trigger_now()
        assert len(frames) == 1
        assert not errors

    def test_late_error(self, make_live, wait_until):
        """Check that errors from before a restart are ignored."""
        camera, errors, frames = make_live()
        old_worker = camera._live_worker
        camera.stop()
        old_worker.error_occurred.emit((DRIVER_ERROR, 'Late error'))
        assert camera.connected
        camera.start()
        old_worker.error_occurred.emit((DRIVER_ERROR, 'Late error'))
        assert camera.is_running
        frames.clear()
        wait_until(lambda: frames)
        assert not errors

    def test_start_twice(self, make_live, wait_until):
        """Check that starting a running camera is safe."""
        camera, errors, frames = make_live()
        wait_until(lambda: frames)
        first_thread = camera._live_thread
        camera.start()
        assert first_thread.isFinished()
        frames.clear()
        wait_until(lambda: len(frames) >= 2)
        assert camera.is_running
        assert not errors


class TestHardwareFeatures:
    """Tests for the features that cameras support in hardware."""

    features = {
        'IDS': ('roi', 'black_level'),
        'ImagingSourceCamera': ('roi', 'color_format', 'black_level'),
        }

    def test_declared_features_exist(self, ids_module):
        """Check that all features have a getter, setter, and property."""
        cls = ids_module.IDS
        assert cls.hardware_supported_features == self.features['IDS']
        for feature in self.features['IDS']:
            assert isinstance(getattr(cls, feature), property)
            assert callable(getattr(cls, f'get_{feature}'))
            assert callable(getattr(cls, f'set_{feature}'))

    def test_not_shared(self, imaging_source_module, make_ids, mocker):
        """Check that cameras of different types can be used together."""
        imaging_source = imaging_source_module.ImagingSourceCamera
        mocker.patch.object(imaging_source, 'find_default_settings',
                            return_value=DEFAULTS / '_imagingsource.ini')
        ids_cameras = []
        for _ in range(2):
            other_camera = imaging_source()
            camera, errors = make_ids()
            assert camera.connected
            assert not errors
            camera.disconnect_()
            ids_cameras.append(camera)
        for camera in ids_cameras:
            assert camera.hardware_supported_features == self.features['IDS']
        assert (set(other_camera.hardware_supported_features)
                == set(self.features['ImagingSourceCamera']))


@parametrize(mode=('live', 'triggered'))
@parametrize(n_chunk_bytes=(0, 64, 71))
# pylint: disable-next=too-many-arguments
def test_chunk_data(n_chunk_bytes, mode, make_ids, fake_camera, wait_until):
    """Check that data that follows the image is discarded."""
    fake_camera.n_chunk_bytes = n_chunk_bytes
    camera, errors = make_ids(mode=mode, exposure=10)
    frames = []
    camera.frame_ready.connect(frames.append)
    camera.start()
    if mode == 'triggered':
        assert camera.trigger_now()
    wait_until(lambda: frames)
    assert frames[0].shape == (480, 640)
    assert (frames[0] == 1 << 4).all()
    assert not errors


@parametrize(reason=('unplugged', 'in_use'))
class TestNotAvailable:
    """Tests for starting a camera that cannot be opened."""

    not_found = DeviceABCErrors.DEVICE_NOT_FOUND.code

    @pytest.fixture(name='measure')
    def fixture_measure(self, mocker):
        """Return a fake main window without any camera viewer."""
        errors = []
        measure = mocker.MagicMock(_dialogs={'camera_viewers': []},
                                   _on_camera_error=errors.append,
                                   errors=errors)
        measure.sender.return_value.text.return_value = DEVICE_NAME
        measure._can_take_camera_from_viewer = partial(
            Measure._can_take_camera_from_viewer, measure
            )
        return measure

    def test_start(self, reason, make_ids, fake_camera):
        """Check that the problem is reported, without exceptions."""
        setattr(fake_camera, reason, True)
        camera, errors = make_ids(mode='live')
        started = []
        camera.started.connect(lambda: started.append(True))
        errors.clear()
        camera.start()
        assert codes(errors)[-1] == self.not_found
        assert DEVICE_NAME in errors[-1][1]
        assert not started
        assert not camera.is_running
        assert not camera.connected

    def test_camera_clicked(self, reason, make_ids, fake_camera, measure):
        """Check that the camera can be selected when it is available."""
        setattr(fake_camera, reason, True)
        camera, _ = make_ids(mode='live')
        measure._make_device.return_value = camera
        for _ in range(2):
            measure.errors.clear()
            Measure._on_camera_clicked(measure)
            assert self.not_found in codes(measure.errors)
            assert not camera.is_running
            for viewer in measure._dialogs['camera_viewers']:
                assert not viewer.isVisible()

        # Now it is available
        setattr(fake_camera, reason, False)
        measure.errors.clear()
        Measure._on_camera_clicked(measure)
        viewer, = measure._dialogs['camera_viewers']
        assert viewer.camera is camera
        assert camera.is_running
        assert not measure.errors

    # pylint: disable-next=too-many-arguments
    def test_select_after_lost(self, reason, make_ids, fake_camera, measure,
                               wait_until):
        """Check that a camera lost in live mode can be selected again."""
        camera, errors = make_ids(mode='live', exposure=10)
        measure._make_device.return_value = camera
        Measure._on_camera_clicked(measure)
        fake_camera.unplugged = True
        wait_until(lambda: not camera.connected)
        fake_camera.unplugged = False
        setattr(fake_camera, reason, True)
        Measure._on_camera_clicked(measure)
        assert not camera.is_running

        setattr(fake_camera, reason, False)
        errors.clear()
        Measure._on_camera_clicked(measure)
        frames = []
        camera.frame_ready.connect(frames.append)
        wait_until(lambda: frames)
        assert camera.is_running
        assert not errors

    # pylint: disable-next=too-many-arguments
    def test_settings_view(self, reason, make_ids, fake_camera, ids_module,
                           mocker):
        """Check that settings can be selected without the camera."""
        setattr(fake_camera, reason, True)
        camera, _ = make_ids()
        mocker.patch(f'{_VIEWS}.make_device', return_value=camera)
        view = CollapsibleCameraView()
        view.set_device(ids_module.IDS, SettingsInfo(DEVICE_NAME, True))
        view._settings_file_selector.addItem(
            'ids', userData=camera.settings.last_file
            )
        view._get_settings_handler()
        assert view._handler
        assert not camera.connected


class TestSettings:
    """Tests for loading settings into the camera, and checking them."""

    def test_calibration_not_saved(self, make_ids):
        """Check that temporary settings do not end up in the file."""
        camera, errors = make_ids(roi='(16, 8, 320, 240)', n_frames=5,
                                  bad_pixels_path='some/folder')
        file = camera.settings.last_file
        before = file.read_text(encoding='utf-8')
        settings = deepcopy(camera.settings)
        # These are the changes made when looking for bad pixels
        settings['camera_settings']['roi'] = '(0, 0, 640, 480)'
        settings['camera_settings']['bad_pixels_path'] = ''
        settings['measurement_settings']['n_frames'] = '1'
        camera.set_settings(settings)
        assert camera.connected
        assert camera.get_roi() == (0, 0, 640, 480)
        assert file.read_text(encoding='utf-8') == before
        assert not errors

    def test_rejected_exposure_not_saved(self, make_ids):
        """Check that the user can still fix an exposure out of range."""
        camera, errors = make_ids(exposure=1e6)
        settings = camera.settings
        assert QObjectSettingsErrors.INVALID_SETTINGS.code in codes(errors)
        assert settings['measurement_settings']['exposure'] == '1000000.0'
        settings.read_again()
        assert settings['measurement_settings']['exposure'] == '1000000.0'

    @parametrize(level=('7', '7.0'))
    def test_black_level_not_saved(self, level, make_ids, fake_camera):
        """Check that the file is unchanged also with a decimal point."""
        camera, errors = make_ids(black_level=level)
        assert camera.black_level == 7
        assert fake_camera['BlackLevel'] == 7
        assert camera.settings['camera_settings']['black_level'] == level
        camera.settings.read_again()
        assert camera.settings['camera_settings']['black_level'] == level
        assert not errors

    @parametrize(exposure=(0.1, 12.3456, 50.808757, 987.654321))
    def test_rounded_exposure(self, exposure, make_ids, fake_camera):
        """Check that the discrete steps of the camera are tolerated."""
        fake_camera.exposure_step = 17.3
        camera, errors = make_ids(exposure=exposure)
        in_camera = fake_camera['ExposureTime'] / 1000
        assert in_camera != exposure
        assert in_camera == pytest.approx(exposure, abs=0.01)
        assert camera.get_exposure() == camera.exposure == exposure
        assert not errors

    @parametrize(gain_step=(0.05, 0.1, 0.2))
    def test_rounded_gain(self, gain_step, make_ids, fake_camera):
        """Check that also the larger steps at high gain are tolerated."""
        fake_camera.gain_step = gain_step
        camera, errors = make_ids()
        n_rounded = 0
        for gain in np.arange(1, 24.01, 0.5):
            camera.settings['measurement_settings']['gain'] = str(gain)
            camera.set_gain()
            n_rounded += abs(fake_camera['Gain'] - gain) > 1e-3
            assert camera.check_loaded_settings()
            assert camera.get_gain() == camera.gain == gain
        assert n_rounded > 40
        assert not errors

    @parametrize('setting,expect,node,value,in_camera',
                 (('exposure', 10, 'ExposureTime', 9900., 9.9),
                  ('gain', 1, 'Gain', 1.1, 1.1),
                  ('gain', 20, 'Gain', 19.5, 19.5)))
    # pylint: disable-next=too-many-arguments
    def test_mismatch(self, setting, expect, node, value, in_camera,
                      make_ids, fake_camera):
        """Check that real differences are reported."""
        camera, errors = make_ids(**{setting: expect})
        assert camera.check_loaded_settings()
        fake_camera.nodes[node].SetValue(value)
        assert not camera.check_loaded_settings()
        assert getattr(camera, f'get_{setting}')() == in_camera
        assert codes(errors) == [CameraErrors.SETTINGS_MISMATCH.code]


@parametrize(has_size_nodes=(True, False))
class TestROI:
    """Tests for setting the region of interest."""

    full = 0, 0, 640, 480
    offset = 160, 120, 320, 240

    @pytest.fixture(name='make_with_roi')
    def fixture_make_with_roi(self, make_ids, fake_camera, has_size_nodes):
        """Return a factory of cameras with a region of interest."""
        if not has_size_nodes:
            del fake_camera.nodes['WidthMax']
            del fake_camera.nodes['HeightMax']
        return lambda roi: make_ids(roi=str(roi))

    def test_limits(self, make_with_roi):
        """Check that the offset does not change the limits."""
        camera, errors = make_with_roi(self.offset)
        assert camera.get_roi() == self.offset
        assert camera.get_roi_size_limits() == ((16, 2), (640, 480),
                                                (8, 2), (2, 2))
        assert camera.sensor_size == (640, 480)
        assert not errors

    def test_set_and_reset(self, make_with_roi):
        """Check that switching among various regions works."""
        camera, errors = make_with_roi(self.offset)
        for roi in ((0, 0, 480, 360), (600, 440, 40, 40), self.offset):
            camera.settings['camera_settings']['roi'] = str(roi)
            camera.set_roi()
            assert camera.get_roi() == roi
            camera.set_roi(no_roi=True)
            assert camera.get_roi() == self.full
        assert not errors

    def test_connect_with_offset(self, make_with_roi, fake_camera):
        """Check that the ROI left by another program does not matter."""
        for node, value in zip(('Width', 'Height', 'OffsetX', 'OffsetY'),
                               (320, 240, 320, 240)):
            fake_camera.nodes[node].SetValue(value)
        camera, errors = make_with_roi(None)
        assert camera.get_roi() == camera.roi == self.full
        assert not errors

    def test_viewer_reset(self, make_with_roi):
        """Check the 'Reset ROI' menu of the viewer."""
        camera, errors = make_with_roi(self.offset)
        viewer = CameraViewer(camera)
        viewer._CameraViewer__reset_roi()
        assert camera.get_roi() == camera.roi == self.full
        camera.settings.read_again()
        assert camera.roi == self.full
        assert not errors

    def test_bad_pixels_finder(self, make_with_roi):
        """Check that bad pixels are searched on the whole sensor."""
        camera, errors = make_with_roi(self.offset)
        BadPixelsFinder(camera)
        assert camera.get_roi() == self.full
        assert not errors


@parametrize(limited_by_rate=(True, False))
class TestExposure:
    """Tests for the exposure time and its relation to the frame rate."""

    @pytest.fixture(name='make_camera')
    def fixture_make_camera(self, make_ids, fake_camera, limited_by_rate):
        """Return a factory of cameras with either behavior."""
        fake_camera.exposure_limited_by_rate = limited_by_rate
        return make_ids

    @staticmethod
    def set_exposure(camera, exposure):
        """Set a new exposure in the settings and in camera."""
        camera.settings['measurement_settings']['exposure'] = str(exposure)
        camera.set_exposure()
        assert camera.get_exposure() == pytest.approx(exposure)

    @parametrize(mode=('live', 'triggered'))
    @parametrize(running=(True, False))
    # pylint: disable-next=too-many-arguments
    def test_limits(self, mode, running, make_camera, fake_camera,
                    limited_by_rate):
        """Check that limits are correct, and leave the camera alone."""
        camera, errors = make_camera(mode=mode, exposure=40)
        if running:
            camera.start()
        fake_camera.writes.clear()
        rate = camera.get_frame_rate()
        longest = 2000 if limited_by_rate else 10000
        assert camera.get_exposure_limits() == (0.028, longest)
        assert not fake_camera.writes
        assert camera.get_frame_rate() == rate
        assert not errors

    @parametrize(exposure=(1000, 1500, 2000))
    def test_long(self, exposure, make_camera):
        """Check that exposures above 1 second are supported."""
        camera, errors = make_camera(exposure=exposure)
        assert camera.get_exposure() == pytest.approx(exposure)
        assert camera.frame_interval == pytest.approx(exposure, rel=0.03)
        assert not errors

    def test_long_and_short(self, make_camera):
        """Check that the frame rate follows changes of the exposure."""
        camera, errors = make_camera(exposure=10)
        for exposure in (1500, 40, 1990, 0.1, 2000, 100):
            self.set_exposure(camera, exposure)
            fastest = 60  # frames per second
            expected_interval = max(exposure, 1000 / fastest)
            assert camera.frame_interval == pytest.approx(expected_interval,
                                                          rel=0.03)
        assert not errors

    @parametrize(disconnect=(True, False))
    def test_connect_again(self, disconnect, make_camera):
        """Check that there is no problem after having used triggers."""
        camera, errors = make_camera(mode='triggered', exposure=10)
        camera.start()  # Frame rate is locked from now on
        camera.stop()
        if disconnect:
            camera.disconnect_()
        camera.settings['measurement_settings']['exposure'] = '1500'
        camera.connect_()
        assert camera.connected
        assert camera.get_exposure() == 1500
        assert camera.frame_interval == pytest.approx(1500, rel=0.03)
        assert not errors

    def test_slow_camera(self, make_camera, fake_camera):
        """Check that only allowed frame rates are used."""
        fake_camera.rate_limits = (0.5, 5.)
        fake_camera.nodes['AcquisitionFrameRate'].value = 5.
        camera, errors = make_camera(exposure=10)
        assert camera.get_exposure() == 10
        assert camera.get_frame_rate() == pytest.approx(5, rel=0.01)
        assert not errors


@parametrize(mode=('live', 'triggered'))
@parametrize(reason=('unplugged', 'stops_only_if_acquiring'))
class TestStop:
    """Tests for stopping when the camera does not cooperate."""

    @pytest.fixture(name='running')
    def fixture_running(self, mode, reason, make_ids, fake_camera):
        """Return a running camera with a problem, and what it emits."""
        camera, errors = make_ids(mode=mode)
        n_stopped = []
        camera.stopped.connect(lambda: n_stopped.append(1))
        camera.start()
        fake_camera.acquiring = False  # Stopped by itself
        setattr(fake_camera, reason, True)
        return camera, errors, n_stopped

    def test_stop(self, running):
        """Check that stopping is completed. A measurement waits for it."""
        camera, errors, n_stopped = running
        assert camera.stop()
        assert not camera.is_running
        assert not camera.busy
        assert len(n_stopped) == 1
        assert not camera.stop()  # Nothing to stop anymore
        assert len(n_stopped) == 1
        assert not errors

    def test_use_again(self, running, reason, fake_camera, wait_until):
        """Check that the same camera works once it is back."""
        camera, errors, _ = running
        camera.disconnect_()
        setattr(fake_camera, reason, False)
        camera.connect_()
        assert camera.connected
        frames = []
        camera.frame_ready.connect(frames.append)
        camera.start()
        if camera.mode == 'triggered':
            assert camera.trigger_now()
        wait_until(lambda: frames)
        assert not errors


class TestOpen:
    """Tests for problems when opening a camera."""

    driver_error = DRIVER_ERROR
    not_found = DeviceABCErrors.DEVICE_NOT_FOUND.code

    @staticmethod
    def check_released(camera, fake_camera):
        """Check that camera does not use the hardware anymore."""
        assert not camera.connected
        assert camera.device is None
        assert camera.datastream is None
        assert camera.remote_node_map is None
        assert not fake_camera.open_device()

    @parametrize('node,reason', (('PixelFormat', 'Mono12'),
                                 ('OffsetX', 'OffsetX'),
                                 ('ExposureTime', 'ExposureTime')))
    def test_failed_step(self, node, reason, make_ids, fake_camera):
        """Check that the camera is released if it is not suitable."""
        nodes = fake_camera.nodes.copy()
        if node == 'PixelFormat':
            fake_camera.nodes[node]._entries = ('Mono8',)
        else:
            del fake_camera.nodes[node]
        camera, errors = make_ids()
        assert codes(errors) == [self.driver_error, self.not_found]
        assert reason in errors[0][1]
        self.check_released(camera, fake_camera)

        # Trying once more makes no difference...
        errors.clear()
        camera.connect_()
        assert codes(errors) == [self.driver_error, self.not_found]
        self.check_released(camera, fake_camera)

        # ...unless the problem is solved
        fake_camera.nodes.update(nodes)
        fake_camera.nodes['PixelFormat']._entries = ('Mono8', 'Mono12')
        errors.clear()
        camera.connect_()
        assert camera.connected
        assert not errors

    def test_listed_twice(self, make_ids, fake_camera):
        """Check that we use the entry that can be opened."""
        fake_camera.listed_twice = True
        camera, errors = make_ids()
        assert camera.connected
        assert not errors

    @parametrize(listed_twice=(True, False))
    def test_in_use(self, listed_twice, make_ids, fake_camera):
        """Check complaints when another program uses the camera."""
        fake_camera.in_use = True
        fake_camera.listed_twice = listed_twice
        camera, errors = make_ids()
        assert codes(errors) == [self.driver_error, self.not_found]
        assert 'in use by another program' in errors[0][1]
        self.check_released(camera, fake_camera)

    def test_opened_twice(self, make_ids, fake_camera):
        """Check that two objects cannot use the same camera."""
        first, first_errors = make_ids()
        second, errors = make_ids()
        assert first.connected
        assert not second.connected
        assert 'in use' in errors[0][1]
        first.disconnect_()
        self.check_released(first, fake_camera)
        errors.clear()
        second.connect_()
        assert second.connected
        assert not errors
        assert not first_errors

    def test_unplugged(self, make_ids, fake_camera):
        """Check complaints when there is no camera."""
        fake_camera.unplugged = True
        camera, errors = make_ids()
        assert codes(errors) == [self.not_found]
        self.check_released(camera, fake_camera)


class TestSDKErrors:
    """Tests for errors that would otherwise close the application."""

    driver_error = DRIVER_ERROR

    def test_library_not_working(self, make_ids, ids_module, monkeypatch):
        """Check complaints if the SDK cannot be used."""
        monkeypatch.setattr(ids_module.ids_peak.Library, 'Initialize',
                            lambda: 1 / 0)
        camera, errors = make_ids()
        assert not camera.connected
        assert codes(errors)[0] == self.driver_error
        assert 'division by zero' in errors[0][1]

    def test_loading_settings(self, make_ids, fake_camera):
        """Check that settings that cannot be loaded are reported."""
        del fake_camera.nodes['Gain']
        camera, errors = make_ids()
        assert codes(errors) == [self.driver_error]
        assert 'no node Gain' in errors[0][1]
        preparing = []
        camera.preparing.connect(preparing.append)
        errors.clear()
        camera.connect_()
        assert codes(errors) == [self.driver_error]
        assert preparing == [True, False]
        assert not camera.connected
        assert not camera.busy
        assert not fake_camera.open_device()

    @parametrize('mode,missing', (('live', None),
                                  ('live', 'AcquisitionStart'),
                                  ('triggered', None),
                                  ('triggered', 'TriggerSource')))
    def test_start(self, mode, missing, make_ids, fake_camera):
        """Check that a camera that cannot be started is released."""
        camera, errors = make_ids(mode=mode)
        if missing:
            del fake_camera.nodes[missing]
        else:
            fake_camera.unplugged = True
        started = []
        camera.started.connect(lambda: started.append(1))
        camera.start()
        assert set(codes(errors)) == {self.driver_error}
        assert 'while starting' in errors[-1][1]
        assert not started
        assert not camera.is_running
        assert not camera.connected
        assert not fake_camera.open_device()

    def test_trigger_not_started(self, make_ids, fake_camera):
        """Check triggering a camera that was not started."""
        camera, errors = make_ids(mode='triggered')
        assert not camera.trigger_now()
        assert codes(errors) == [self.driver_error]
        assert 'not started' in errors[0][1]
        assert not camera.busy
        assert not fake_camera.acquiring

    def test_trigger_disconnected(self, make_ids, fake_camera):
        """Check triggering a camera that could not be connected."""
        fake_camera.unplugged = True
        camera, errors = make_ids(mode='triggered')
        errors.clear()
        assert not camera.trigger_now()
        assert codes(errors) == [DeviceABCErrors.DEVICE_NOT_FOUND.code]
        assert not camera.busy

    @parametrize(mode=('live', 'triggered'))
    def test_always_aborted(self, mode, make_ids, fake_camera, wait_until):
        """Check that we do not try forever to get a frame."""
        camera, errors = make_ids(mode=mode)
        fake_camera.always_aborts = True
        # Stop aborting at some point, as there would be no
        # way to interrupt a method that never gives up
        stop = threading.Timer(2, setattr,
                               (fake_camera, 'always_aborts', False))
        stop.start()
        camera.start()
        if mode == 'triggered':
            assert not camera.trigger_now()
        wait_until(lambda: errors)
        stop.cancel()
        assert codes(errors) == [self.driver_error]
        assert 'No reason' in errors[0][1]

    @parametrize(reader=('frame_interval', 'get_black_level',
                         'get_black_level_limits', 'get_exposure_limits',
                         'get_frame_rate', 'get_gain_limits',
                         'get_roi_size_limits', 'get_settings_handler',
                         'image_info', 'intensity_limits', 'sensor_size',
                         'set_black_level', 'time_to_image_ready'))
    def test_reading(self, reader, make_ids, fake_camera):
        """Check reading information from a camera that was unplugged."""
        camera, errors = make_ids()
        fake_camera.unplugged = True
        value = getattr(camera, reader)
        if callable(value):
            value()
        assert set(codes(errors)) == {self.driver_error}
        assert 'Device lost' in errors[0][1]

    def test_set_settings(self, make_ids, fake_camera):
        """Check giving new settings to a camera that was unplugged."""
        camera, errors = make_ids()
        fake_camera.unplugged = True
        qtc.QMetaObject.invokeMethod(
            camera, 'set_settings',
            qtc.Q_ARG(object, deepcopy(camera.settings))
            )
        assert not camera.connected
        assert DeviceABCErrors.DEVICE_NOT_FOUND.code in codes(errors)

    @parametrize(state=('connected', 'disconnected'))
    def test_find_bad_pixels(self, state, make_ids, fake_camera):
        """Check preparing to find bad pixels when unplugged."""
        camera, errors = make_ids(mode='triggered')
        fake_camera.unplugged = True
        if state == 'disconnected':
            camera.disconnect_()
        # Finding bad pixels loads new settings, i.e., it reconnects. The
        # finder then uses .image_info even if the camera is not there.
        BadPixelsFinder(camera)
        assert not camera.connected
        assert camera.image_info
        assert DeviceABCErrors.DEVICE_NOT_FOUND.code in codes(errors)

    @parametrize('roi,in_file', (('(16, 8, 320, 240)', '(16, 8, 320, 240)'),
                                 ('None', '(0, 0, 640, 480)')))
    @parametrize(state=('stopped', 'live', 'disconnected'))
    # pylint: disable-next=too-many-arguments
    def test_viewer_reset_roi(self, state, roi, in_file, make_ids,
                              fake_camera, wait_until):
        """Check 'Reset ROI' for a camera that was unplugged."""
        camera, errors = make_ids(mode='live', roi=roi)
        viewer = CameraViewer(camera)
        if state != 'stopped':
            camera.start()
        fake_camera.unplugged = True
        if state == 'disconnected':
            wait_until(lambda: not camera.connected)
            errors.clear()
        viewer._CameraViewer__reset_roi()
        if state == 'disconnected':
            assert codes(errors) == [DeviceABCErrors.DEVICE_NOT_FOUND.code]
        else:
            assert set(codes(errors)) == {self.driver_error}
            assert 'resetting the ROI: Device lost' in errors[0][1]
        assert not camera.is_running
        camera.settings.read_again()
        assert camera.settings['camera_settings']['roi'] == in_file

    def test_no_black_level(self, make_ids, fake_camera):
        """Check that models without a black level can be used."""
        camera, errors = make_ids()
        options = camera.get_settings_handler()['camera_settings']
        assert 'black_level' in options
        camera.disconnect_()
        node = fake_camera.nodes.pop('BlackLevel')
        camera.connect_()
        assert camera.connected
        options = camera.get_settings_handler()['camera_settings']
        assert 'black_level' not in options
        assert 'roi' in options
        camera.start()
        camera.stop()
        camera.disconnect_()

        fake_camera.nodes['BlackLevel'] = node
        camera.connect_()
        assert 'black_level' in camera.hardware_supported_features
        assert not errors


class TestInfo:
    """Tests for information about the camera shown to users."""

    def test_binning(self, make_ids):
        """Check that binning is left to ViPErLEED."""
        camera, errors = make_ids(binning=2)
        assert camera.get_binning() == 0
        assert camera.get_binning_limits() == (1, 480)
        assert camera.binning == 2
        assert not errors

    def test_dark_level_not_optimized(self, make_ids):
        """Check that we do not promise what is not implemented."""
        camera, _ = make_ids()
        assert not camera.calibration_tasks['starting']
        options = camera.get_settings_handler()['camera_settings']
        tooltip = options['black_level']._info.toolTip()
        assert 'Dark Level' in tooltip
        assert 'automatically' not in tooltip

    def test_no_output(self, make_ids, fake_camera, capsys):
        """Check that errors are not only written to the terminal."""
        camera, errors = make_ids(mode='live')
        camera.start()
        fake_camera.unplugged = True
        assert camera.image_info
        camera.stop()
        assert errors
        assert 'EXCEPTION' not in capsys.readouterr().out
