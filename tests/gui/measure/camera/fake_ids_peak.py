"""Module fake_ids_peak of viperleed.tests.gui.measure.camera.

Contains a stand-in for the parts of the IDS peak SDK that are used by
viperleed.gui.measure.camera.idscamera. It allows running the driver
without the SDK and without a camera.

The behavior is modeled on the IDS peak manual. In particular:
- Frames need a queued buffer. They are lost if there is none.
- An acquisition in SingleFrame mode ends by itself after one frame.
- The payload contains the image, then all the chunks that are enabled.
- Nodes that affect the payload are read-only if TLParamsLocked is 1,
  and during an acquisition.
- AcquisitionStop has an effect only at the end of the current image.
- The maximum of Width (Height) shrinks with OffsetX (OffsetY), but
  WidthMax (HeightMax) does not.
- AcquisitionFrameRate is read-only while TriggerMode is On.
- There is one TriggerMode for each entry of TriggerSelector.
- A device stays open as long as there are references to it.
- Each KillWait aborts one WaitForFinishedBuffer: either the current one,
  or the next one, even if acquisition is started again in the meantime.
Behavior that is not documented, or that may depend on the camera
model, can be selected via the attributes of FakeCamera.
"""

__authors__ = (
    'Florian Dörr (@FlorianDoerr)',
    )
__copyright__ = 'Copyright (c) 2019-2026 ViPErLEED developers'
__created__ = '2026-12-23'
__license__ = 'GPLv3+'

import ctypes
import threading
import time
from types import ModuleType
import weakref

import numpy as np

# pylint: disable=invalid-name          # Same names as in the SDK
# pylint: disable=missing-function-docstring


DEVICE_NAME = 'FakeCam U3-0000'
INFINITE_TIMEOUT = 0xFFFFFFFFFFFFFFFF
_POLL_INTERVAL = 0.002  # seconds


class PeakException(Exception):
    """Base class of all the fake SDK errors."""


class AbortedException(PeakException):
    """Waiting for a buffer was interrupted by KillWait."""


class BadAccessException(PeakException):
    """Something is not accessible right now."""


class InvalidArgumentException(PeakException):
    """There is no such entry."""


class IOException(PeakException):
    """Communication with the camera failed."""


class NotFoundException(PeakException):
    """There is no such node."""


class OutOfRangeException(PeakException):
    """A value is outside the limits of a node."""


class TimeoutException(PeakException):
    """No buffer arrived in time."""


class WouldBlockForeverError(RuntimeError):
    """The real SDK would never return from this call."""


class _Entry:  # pylint: disable=too-few-public-methods
    """An entry of an enumeration node."""

    def __init__(self, name):
        self._name = name

    def SymbolicValue(self):
        return self._name


class _Node:
    """One of the nodes (i.e., features) of a camera."""

    # pylint: disable-next=too-many-arguments
    def __init__(self, camera, name, value=None, limits=(None, None),
                 increment=1, entries=(), writeable=lambda: True):
        self._camera = camera
        self._entries = entries
        self._increment = increment
        self._limits = limits
        self._writeable = writeable
        self.name = name
        self.value = value

    def _limit(self, index):
        self._camera.raise_if_unplugged()
        limit = self._limits[index]
        return limit() if callable(limit) else limit

    def _set(self, value):
        self._camera.raise_if_unplugged()
        if not self._writeable():
            raise BadAccessException(f'Node {self.name} is not writeable')
        self._camera.writes.append((self.name, value))
        self.value = value

    def CurrentEntry(self):
        self._camera.raise_if_unplugged()
        return _Entry(self.value)

    def Execute(self):
        self._camera.raise_if_unplugged()
        self._camera.execute(self.name)

    def Increment(self):
        return self._increment

    def Maximum(self):
        return self._limit(1)

    def Minimum(self):
        return self._limit(0)

    def SetCurrentEntry(self, entry):
        if entry not in self._entries:
            raise InvalidArgumentException(f'{self.name} has no entry {entry}')
        self._set(entry)

    def SetValue(self, value):
        _min, _max = self.Minimum(), self.Maximum()
        if not _min <= value <= _max:
            raise OutOfRangeException(
                f'{self.name}: {value} not between {_min} and {_max}'
                )
        self._set(value)

    def Value(self):
        self._camera.raise_if_unplugged()
        return self.value

    def WaitUntilDone(self, timeout=500):
        end = time.monotonic() + timeout / 1000
        self._camera.raise_if_unplugged()
        while self.name == 'AcquisitionStop' and self._camera.is_acquiring:
            if time.monotonic() > end:
                raise TimeoutException(f'{self.name} is not done')
            time.sleep(_POLL_INTERVAL)


class _ExposureNode(_Node):
    """The ExposureTime node: discrete, and related to the frame rate."""

    def SetValue(self, value):
        super().SetValue(value)
        step = self._camera.exposure_step
        if step:
            self.value = max(round(value / step), 1) * step
        # The camera reduces its frame rate if it
        # does not fit, but never increases it again.
        rate = self._camera.nodes['AcquisitionFrameRate']
        rate.value = min(rate.value, 1e6 / self.value)


class _GainNode(_Node):
    """The Gain node: a factor, but its steps may be constant in dB."""

    def SetValue(self, value):
        super().SetValue(value)
        step = self._camera.gain_step
        if step:
            gain_db = round(20 * np.log10(value) / step) * step
            self.value = min(10**(gain_db / 20), self.Maximum())


class _TriggerModeNode(_Node):
    """The TriggerMode node. Its value is the one for ExposureStart."""

    def SetCurrentEntry(self, entry):
        old_value = self.value
        super().SetCurrentEntry(entry)
        if self._camera['TriggerSelector'] != 'ExposureStart':
            # Has set the mode of another trigger, which we ignore
            self.value = old_value


# pylint: disable-next=too-many-instance-attributes
class FakeCamera:
    """The state of a simulated camera.

    Attributes
    ----------
    always_aborts : bool
        Whether waiting for frames is aborted for no reason.
    exposure_limited_by_rate : bool
        Whether exposure times that do not fit the current frame rate
        are rejected. If False, setting a long exposure automatically
        reduces the frame rate, as described in the IDS manual.
    exposure_step : float
        If non-zero, the exposure is a multiple of this (microseconds).
    frame_delay : float
        Time (seconds) between triggering and the arrival of a frame.
    gain_step : float
        If non-zero, the gain is a multiple of this (decibel).
    incomplete_frames : set of int
        The frames that arrive damaged. The first one is number 1.
    in_use : bool
        Whether another program is using the camera.
    live_period : float or None
        Time (seconds) between frames in live mode. If None, it
        is determined by the exposure time and the frame rate.
    lost_frames : set of int
        The frames that never arrive. The first one is number 1.
    nodes : dict
        The features of the camera. Items can be removed to
        simulate models that do not have them.
    listed_twice : bool
        Whether the camera is also listed in a way that cannot be used.
    n_chunk_bytes : int
        How much data follows each image.
    n_no_buffer : int
        How many frames were lost for a lack of buffers.
    sends_frames : bool
        Set this to False to have no more frames.
    stops_only_if_acquiring : bool
        Whether AcquisitionStop is an error if there is nothing to stop.
    unplugged : bool
        Whether the camera is gone.
    writes : list
        Names and values of all the nodes written.
    """

    exposure_max = 10e6     # microseconds
    rate_limits = 0.5, 60.  # hertz
    sensor = 640, 480

    def __init__(self):
        """Initialize a camera with its power-up settings."""
        self.always_aborts = False
        self.exposure_limited_by_rate = False
        self.exposure_step = 0
        self.frame_delay = 0
        self.gain_step = 0
        self.in_use = False
        self.incomplete_frames = set()
        self.live_period = None
        self.lost_frames = set()
        self.listed_twice = False
        self.n_chunk_bytes = 0
        self.n_no_buffer = 0
        self.sends_frames = True
        self.stops_only_if_acquiring = False
        self.unplugged = False
        self.writes = []

        self.acquiring = False
        self.acquisition_start = 0
        self.last_image_end = 0
        self.n_frames = 0
        self.open_device = lambda: None  # Weak reference to a _Device
        self.stream = None
        self.nodes = {n.name: n for n in self._make_nodes()}

    def __getitem__(self, node_name):
        """Return the value of a node."""
        return self.nodes[node_name].value

    @property
    def bytes_per_pixel(self):
        """Return the number of bytes per pixel."""
        return 1 if self['PixelFormat'] == 'Mono8' else 2

    @property
    def is_acquiring(self):
        """Return whether the last image is not over yet."""
        return self.acquiring or time.monotonic() < self.last_image_end

    @property
    def is_live(self):
        """Return whether frames are acquired without triggers."""
        return (self.acquiring and self['TriggerMode'] == 'Off'
                and self['AcquisitionMode'] == 'Continuous')

    @property
    def period(self):
        """Return the time between live frames in seconds."""
        if self.live_period is not None:
            return self.live_period
        return max(self['ExposureTime'] / 1e6,
                   1 / self['AcquisitionFrameRate'])

    def execute(self, command):
        """Execute a command node."""
        if command == 'AcquisitionStart':
            self.acquiring = True
            self.acquisition_start = time.monotonic()
        elif command == 'AcquisitionStop':
            if not self.acquiring and self.stops_only_if_acquiring:
                raise BadAccessException('Nothing to stop')
            if self.is_live:
                self.last_image_end = (self.acquisition_start
                                       + self['ExposureTime'] / 1e6)
            self.acquiring = False
        elif command == 'TriggerSoftware':
            if not self.acquiring or self['TriggerMode'] != 'On':
                return
            self.stream.expose(time.monotonic() + self.frame_delay)
            if self['AcquisitionMode'] == 'SingleFrame':
                self.acquiring = False

    def raise_if_unplugged(self):
        """Complain if the camera is not there."""
        if self.unplugged:
            # Has no power. It will not be acquiring when plugged in again
            self.acquiring = False
            self.last_image_end = 0
            raise IOException('Device lost')

    def _make_nodes(self):
        """Yield all the features of this camera."""
        width, height = self.sensor

        def _not_locked():
            return not self['TLParamsLocked'] and not self.is_acquiring

        def _longest_exposure():
            if self.exposure_limited_by_rate:
                return 1e6 / self['AcquisitionFrameRate']
            return self.exposure_max

        def _fastest_rate():
            return min(self.rate_limits[1], 1e6 / self['ExposureTime'])

        for name, size, minimum, increment, offs in (
                ('Width', width, 16, 8, 'OffsetX'),
                ('Height', height, 2, 2, 'OffsetY'),
                ):
            yield _Node(self, f'{name}Max', size, writeable=lambda: False)
            yield _Node(
                self, name, size, increment=increment, writeable=_not_locked,
                limits=(minimum, lambda s=size, o=offs: s - self[o]),
                )
            yield _Node(
                self, offs, 0, increment=2, writeable=_not_locked,
                limits=(0, lambda s=size, n=name: s - self[n]),
                )
        yield _Node(self, 'AcquisitionFrameRate', 25.,
                    limits=(self.rate_limits[0], _fastest_rate),
                    writeable=lambda: self['TriggerMode'] == 'Off')
        yield _ExposureNode(self, 'ExposureTime', 10000.,
                            limits=(28., _longest_exposure))
        yield _Node(self, 'BlackLevel', 1., limits=(0., 255.))
        yield _GainNode(self, 'Gain', 1., limits=(1., 24.), increment=0.01)
        yield _Node(self, 'TLParamsLocked', 0, limits=(0, 1))
        for name, *entries in (
                # The first entry is the current one
                ('AcquisitionMode', 'Continuous', 'SingleFrame'),
                ('PixelFormat', 'Mono8', 'Mono10', 'Mono12'),
                ('TriggerMode', 'Off', 'On'),
                ('TriggerSelector', 'ExposureStart', 'ExposureEnd'),
                ('TriggerSource', 'Line0', 'Software'),
                ):
            cls = _TriggerModeNode if name == 'TriggerMode' else _Node
            yield cls(self, name, entries[0], entries=entries,
                      writeable=_not_locked)
        for name in ('AcquisitionStart', 'AcquisitionStop',
                     'TriggerSoftware'):
            yield _Node(self, name)


class _Buffer:
    """Memory for one frame."""

    def __init__(self, size):
        self._memory = (ctypes.c_ubyte * size)()
        self._shape = 0, 0
        self.incomplete = False
        self.ready_at = 0

    def fill(self, number, camera, ready_at):
        """Store a frame in which all pixels are equal to number."""
        self._shape = camera['Height'], camera['Width']
        self.incomplete = number in camera.incomplete_frames
        self.ready_at = ready_at
        dtype = np.uint8 if camera.bytes_per_pixel == 1 else '<u2'
        frame = np.full(self._shape, number, dtype=dtype).tobytes()
        frame += b'\xff' * camera.n_chunk_bytes
        assert len(frame) == self.Size()
        ctypes.memmove(self._memory, frame, len(frame))

    def BasePtr(self):
        return ctypes.addressof(self._memory)

    def HasImage(self):
        return True

    def Height(self):
        return self._shape[0]

    def IsIncomplete(self):
        return self.incomplete

    def Size(self):
        return len(self._memory)

    def Width(self):
        return self._shape[1]


class _DataStream:
    """The part of the SDK that delivers frames."""

    def __init__(self, camera):
        self._announced = []
        self._camera = camera
        self._finished = []
        self._grabbing = False
        self._lock = threading.RLock()
        self._n_kills = 0
        self._queued = []
        self.n_timeouts = 0
        camera.stream = self

    @property
    def n_queued(self):
        """Return how many buffers are available for new frames."""
        return len(self._queued)

    def expose(self, ready_at):
        """Acquire one frame that will be available at a given time."""
        camera = self._camera
        with self._lock:
            camera.n_frames += 1
            if not camera.sends_frames or not self._grabbing:
                return
            if camera.n_frames in camera.lost_frames:
                return
            if not self._queued:
                camera.n_no_buffer += 1
                return
            buffer = self._queued.pop(0)
            buffer.fill(camera.n_frames, camera, ready_at)
            self._finished.append(buffer)

    def _acquire_live_frames(self):
        """Produce the frame that became ready since the last call."""
        camera = self._camera
        now = time.monotonic()
        if camera.is_live and now - camera.acquisition_start >= camera.period:
            camera.acquisition_start = now
            self.expose(now)

    def _get_finished(self):
        """Return a buffer that is ready, if any."""
        self._acquire_live_frames()
        if self._finished and self._finished[0].ready_at <= time.monotonic():
            return self._finished.pop(0)
        return None

    def AllocAndAnnounceBuffer(self, size):
        self._camera.raise_if_unplugged()
        buffer = _Buffer(size)
        self._announced.append(buffer)
        return buffer

    def AnnouncedBuffers(self):
        return tuple(self._announced)

    def Flush(self, _):
        self._camera.raise_if_unplugged()
        with self._lock:
            self._queued.clear()
            self._finished.clear()

    def IsGrabbing(self):
        return self._grabbing

    def KillWait(self):
        self._n_kills += 1

    def NumBuffersAnnouncedMinRequired(self):
        return 1

    def QueueBuffer(self, buffer):
        self._camera.raise_if_unplugged()
        with self._lock:
            if (buffer not in self._announced
                    or buffer in (*self._queued, *self._finished)):
                raise BadAccessException('Buffer cannot be queued')
            self._queued.append(buffer)

    def RevokeBuffer(self, buffer):
        if buffer in self._queued:
            raise BadAccessException('Buffer is still queued')
        self._announced.remove(buffer)

    def StartAcquisition(self):
        self._camera.raise_if_unplugged()
        self._grabbing = True

    def StopAcquisition(self, _):
        self._camera.raise_if_unplugged()
        self._grabbing = False

    def WaitForFinishedBuffer(self, timeout):
        start = time.monotonic()
        while True:
            if self._camera.always_aborts:
                raise AbortedException('No reason')
            if self._n_kills:
                self._n_kills -= 1
                raise AbortedException('Killed')
            with self._lock:
                buffer = self._get_finished()
            if buffer:
                return buffer
            if (timeout == INFINITE_TIMEOUT and not self._finished
                    and not self._camera.is_live):
                raise WouldBlockForeverError('No frame will ever arrive')
            if time.monotonic() - start > timeout / 1000:
                self.n_timeouts += 1
                raise TimeoutException(f'No buffer after {timeout} ms')
            time.sleep(_POLL_INTERVAL)


class _NodeMap:  # pylint: disable=too-few-public-methods
    """Access to the features of a camera."""

    def __init__(self, camera):
        self._camera = camera

    def FindNode(self, name):
        camera = self._camera
        camera.raise_if_unplugged()
        if name == 'PayloadSize':
            size = camera['Width'] * camera['Height'] * camera.bytes_per_pixel
            size += camera.n_chunk_bytes
            return _Node(camera, name, size, writeable=lambda: False)
        try:
            return camera.nodes[name]
        except KeyError:
            raise NotFoundException(f'There is no node {name}') from None


class _Device:
    """An open camera. Stands also for its remote device and streams."""

    def __init__(self, camera):
        self._camera = camera

    def DataStreams(self):
        return (self,)

    def NodeMaps(self):
        return (_NodeMap(self._camera),)

    def OpenDataStream(self):
        return _DataStream(self._camera)

    def RemoteDevice(self):
        return self


class _DeviceDescriptor:
    """A camera that was found, but that may not be open."""

    def __init__(self, camera, usable=True):
        self._camera = camera
        self._usable = usable

    def DisplayName(self):
        return DEVICE_NAME

    def IsOpenable(self, _):
        return (self._usable and not self._camera.in_use
                and not self._camera.open_device())

    def OpenDevice(self, access):
        if not self.IsOpenable(access):
            raise BadAccessException('Device is already open')
        device = _Device(self._camera)
        self._camera.open_device = weakref.ref(device)
        return device


class _DeviceManager:
    """The list of the cameras available."""

    def __init__(self, camera):
        self._camera = camera

    def Devices(self):
        if self._camera.unplugged:
            return ()
        devices = (_DeviceDescriptor(self._camera),)
        if self._camera.listed_twice:
            devices = (_DeviceDescriptor(self._camera, usable=False),
                       *devices)
        return devices

    def Instance(self):
        return self

    def Update(self):
        pass


class _Library:
    """Initialization of the SDK."""

    def Close(self):
        pass

    def Initialize(self):
        pass


def make_fake_sdk(camera):
    """Return modules to be used in place of the ones of IDS peak.

    Parameters
    ----------
    camera : FakeCamera
        The only camera known to the fake SDK.

    Returns
    -------
    modules : dict
        Keys are module names, values are the fake modules.
    """
    names = ('ids_peak', 'ids_peak.ids_peak', 'ids_peak.ids_peak_ipl_extension',
             'ids_peak_ipl', 'ids_peak_ipl.ids_peak_ipl')
    modules = {name: ModuleType(name) for name in names}
    for name, module in modules.items():
        package, _, module_name = name.rpartition('.')
        if package:
            setattr(modules[package], module_name, module)
        else:
            module.__path__ = []

    sdk = modules['ids_peak.ids_peak']
    for exc in (AbortedException, BadAccessException,
                InvalidArgumentException, IOException, NotFoundException,
                OutOfRangeException, TimeoutException):
        setattr(sdk, exc.__name__, exc)
    for constant in ('AcquisitionStopMode_Default',
                     'AcquisitionStopMode_Kill',
                     'DataStreamFlushMode_DiscardAll',
                     'DeviceAccessType_Control'):
        setattr(sdk, constant, constant)
    sdk.DeviceManager = _DeviceManager(camera)
    sdk.Library = _Library()
    sdk.Timeout = ModuleType('Timeout')
    sdk.Timeout.INFINITE_TIMEOUT = INFINITE_TIMEOUT
    return modules
