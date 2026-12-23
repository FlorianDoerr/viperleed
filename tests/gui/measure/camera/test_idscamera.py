"""Tests for module idscamera of viperleed.gui.measure.camera.

All tests use the fake IDS peak SDK defined in fake_ids_peak.
"""

__authors__ = (
    'Florian Dörr (@FlorianDoerr)',
    )
__copyright__ = 'Copyright (c) 2019-2026 ViPErLEED developers'
__created__ = '2026-12-23'
__license__ = 'GPLv3+'

import pytest
from pytest_cases import parametrize

from viperleed.gui.measure.camera.abc import CameraErrors

# pylint: disable=protected-access

# The fake SDK complains rather than wait forever. Should
# this not be enough, do not block all the other tests.
pytestmark = pytest.mark.timeout(60)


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
        assert codes(errors) == [CameraErrors.DRIVER_ERROR.code]
        assert 'Device lost' in errors[0][1]
