import ids_peak.ids_peak as ids_peak
from contextlib import suppress
import ctypes
from functools import wraps

import numpy as np
import inspect
import atexit
import gc
from PyQt5 import QtCore as qtc

from viperleed.gui.measure.camera.abc import CameraABC
from viperleed.gui.measure.camera.abc import CameraErrors
from viperleed.gui.measure.classes.abc import DeviceABCErrors
from viperleed.gui.measure.classes.abc import SettingsInfo
from viperleed.gui.measure import hardwarebase as base
from viperleed.gui.measure.classes.abc import QObjectSettingsErrors
from viperleed.gui.measure.dialogs.settingsdialog import SettingsHandler
from viperleed.gui.measure.dialogs.settingsdialog import SettingsTag
from viperleed.gui.measure.widgets.spinboxes import CoercingSpinBox


_lib_init = False

# How much longer than expected to wait for a frame (msec)
_LIVE_TIMEOUT = 1500
_TRIGGER_TIMEOUT = 5000

# How much longer than one frame to wait for the camera to stop (msec)
_STOP_TIMEOUT = 500

# How many times in a row waiting for a live frame
# can time out before considering the camera lost
_MAX_LIVE_TIMEOUTS = 3

# How many times in a row waiting for a frame can be aborted before
# considering it an error. See LiveWorker for why it may be aborted.
_MAX_ABORTS = 10

# How many times to trigger for getting a frame without missing data
_MAX_TRIGGERS = 3

# How far the camera may round the values that we set, as it can only do
# discrete steps. For the exposure (msec), they are about the time needed
# to read one line of the sensor, normally a few 10 usec. The gain is a
# factor: its steps may grow with it. The relative part is large enough
# for steps of 0.2 dB, as the manual only says that they depend on the
# sensor.
_EXPOSURE_ROUNDING = {'atol': 0.05}
_GAIN_ROUNDING = {'atol': 0.05, 'rtol': 0.01}


class IDSErrors(base.ViPErLEEDErrorEnum):
    """Errors that are specific to IDS cameras."""

    # Leave some space for more CameraErrors, which start at 200
    DRIVER_ERROR = (250, 'Camera {} reported an error while {}: {}')


def _close_library():
    """Closes the IDS peak Library."""
    global _lib_init
    gc.collect()
    try:
        ids_peak.Library.Close()
    except Exception:
        pass
    _lib_init = False

def _initialize_library():
    """Initialize the IDS peak library once per process."""
    global _lib_init
    if not _lib_init:
        ids_peak.Library.Initialize()    
        _lib_init = True
atexit.register(_close_library)

def _reports_errors(fallback):
    """Report SDK errors of an IDS method, and return fallback instead.

    This is for methods that can be called when the camera may have been
    lost without us knowing yet. The application would be closed if any
    exception were to reach Qt.
    """
    def _decorator(func):
        @wraps(func)
        def _wrapper(self, *args):
            try:
                return func(self, *args)
            except self.exceptions as exc:
                self.emit_error(IDSErrors.DRIVER_ERROR, self.name,
                                'exchanging information', exc)
                return fallback
        return _wrapper
    return _decorator

class LiveWorker(qtc.QObject):
    """Worker thread for live mode."""
    error_occurred = qtc.pyqtSignal(tuple)
    frame_ready = qtc.pyqtSignal(np.ndarray)

    def __init__(self, camera, datastream, timeout):
        """Initialize instance.

        Parameters
        ----------
        camera : IDS
            The camera that acquires the frames.
        datastream : ids_peak.DataStream
            Where to get the frames from.
        timeout : int
            How long to wait for each frame, in milliseconds.
        """
        super().__init__()
        self.camera = camera
        self.datastream = datastream
        self.timeout = timeout
        # Set here rather than in run, as
        # stop may be called before run begins
        self._running = True

    @qtc.pyqtSlot()
    def run(self):
        """Runs the while loop for camera buffers."""
        n_aborts = 0
        n_timeouts = 0
        while self._running:
            try:
                image = self._get_image()
            except ids_peak.AbortedException as exc:
                # Normally because of stop(), which ends the loop. If
                # not, it is left over from stopping the previous time:
                # KillWait aborts the next wait if there is none now.
                n_aborts += 1
                if n_aborts < _MAX_ABORTS:
                    continue
                self._report_error(IDSErrors.DRIVER_ERROR,
                                   'acquiring live frames', exc)
                return
            except ids_peak.TimeoutException:
                n_aborts = 0
                n_timeouts += 1
                if n_timeouts < _MAX_LIVE_TIMEOUTS:
                    continue
                self._report_error(CameraErrors.TIMEOUT,
                                   round(n_timeouts * self.timeout / 1000, 1))
                return
            # Exceptions cannot be handled outside of this thread
            # pylint: disable-next=broad-exception-caught
            except Exception as exc:
                self._report_error(IDSErrors.DRIVER_ERROR,
                                   'acquiring live frames', exc)
                return
            n_aborts = 0
            n_timeouts = 0
            if image is not None:
                self.frame_ready.emit(image)

    def stop(self):
        """Stops the while loop."""
        self._running = False
        try:
            self.datastream.KillWait()
        except self.camera.exceptions:
            # The loop ends anyway at the next timeout
            pass

    def _get_image(self):
        """Return a copy of the next frame, or None if it is unusable."""
        buffer = self.datastream.WaitForFinishedBuffer(self.timeout)
        try:
            if not buffer.HasImage() or buffer.IsIncomplete():
                return None
            return self.camera._process_ids_mono12_buffer(buffer)
        finally:
            self.datastream.QueueBuffer(buffer)

    def _report_error(self, error, *info):
        """Emit an error, unless it occurred while stopping."""
        if self._running:
            base.emit_error(self, error, self.camera.name, *info)

class IDS(CameraABC):
    """Concrete subclass of CameraABC handling IDS_peak Cameras."""

    _mandatory_settings = (
        # pylint: disable=protected-access
        # Needed for extending
        *CameraABC._mandatory_settings,
        ('camera_settings', 'black_level'),
        )

    # Do not .extend() the list of CameraABC, which all cameras share
    hardware_supported_features = ('roi', 'black_level')

    def __init__(self, *args, settings=None, parent=None, **kwargs):
        """Initialize instance."""
        self.device = None
        self.datastream = None
        self.remote_node_map = None
        self._acquiring = False
        self.has_zero_minimum = False
        self._supports_trigger_burst = False
        self.__black_level = -1
        self._longest_exposure = np.inf  # msec. Known when open.
        self._last_roi = (0, 0, 1936, 1216)
        
        self._live_thread = None
        self._live_worker = None
        super().__init__(ids_peak,*args,settings=settings, parent=parent, **kwargs)

    @property
    def exceptions(self):
        """Return a tuple of camera exceptions.

        Returns
        -------
        exceptions : tuple
            Each element is an Exception subclass of exceptions
            that the camera may raise in case internal driver
            errors occur.
        """
        return tuple( cls for _, cls in inspect.getmembers(ids_peak, inspect.isclass) if issubclass(cls, Exception) )

    @property
    def extra_delay(self):
        """Return the interval spent not measuring when triggered (msec).
        
        Returns
        -------
        extra_delay : float
            Extra time in milliseconds required by the camera
            to complete a triggering cycle.
        """
        return 30

    @property
    @_reports_errors(fallback=(1936, 1216, 2, 1))
    def image_info(self):
        """Return information about the last image.

        Returns
        -------
        width, height : int
            Width and height of the image in pixels
        n_bytes : int
            Number of bytes per pixel and per color
        n_colors : int
            Number of color channels
        """
        if self.remote_node_map is None:
            return 1936, 1216, 2, 1

        width = self.remote_node_map.FindNode("Width").Value()
        height = self.remote_node_map.FindNode("Height").Value()
        
        pixel_format = self.remote_node_map.FindNode("PixelFormat").CurrentEntry().SymbolicValue() 
        if "16" in pixel_format:
            n_bytes = 2
        elif "12p" in pixel_format or "10p" in pixel_format:
            n_bytes = 2  
        elif "12" in pixel_format or "10" in pixel_format:
            n_bytes = 2 
        else:
            n_bytes = 1

        #only monochromatic ids cameras are used
        n_colors = 1
        return width, height, n_bytes, n_colors

    @property
    @_reports_errors(fallback=(0, 65520))
    def intensity_limits(self):
        """Return the minimum and maximum value for a pixel.

        Returns
        -------
        pixel_min : int
            Minimum intensity for a pixel
        pixel_max : int
            Maximum intensity for a pixel
        """
        if self.remote_node_map is None:
            return 0, 65520
        else:
            pixel_format = self.remote_node_map.FindNode("PixelFormat").CurrentEntry().SymbolicValue()

            if "12" in pixel_format:  #Mono12
                n_bytes = 2  
                dyn_range = 12
            elif  "10" in pixel_format: #Mono10
                n_bytes = 2
                dyn_range = 10 
            else:                       #Mono8
                n_bytes = 1
                dyn_range = 8  

            max_bit = n_bytes * 8

            if max_bit >= dyn_range:
                self.has_zero_minimum = True
            else:
                self.has_zero_minimum = False

            if self.has_zero_minimum:
                min_bit = 0
                delta = 1
            else:
                min_bit = max_bit - dyn_range
                delta = 0

            pixel_min = 2**min_bit-delta
            pixel_max = 2**max_bit - 2**(max_bit-dyn_range) +2**min_bit - 1

            return pixel_min, pixel_max

    @property
    def is_running(self):
        """Return whether the camera is currently running.
        
        Returns
        -----
        running: bool
            True if the camera firmware is currently acquiring or
            processing images, False otherwise.
        """
        if not self._acquiring:
            running = False
        else:
            running = True
        return running

    @property
    def black_level(self):
        """Return the black-level setting of the camera.

        The black level is a measure of a minimum photon intensity
        at pixels. Pixels illuminated with less than this intensity
        will appear in images as having self.intensity_limits[0]
        intensity. Therefore, black_level determines the lower limit
        at which image-intensity histograms are 'cut'.
        """
        try:
            # The value read from the camera (see below) is a float
            black_level = round(
                self.settings.getfloat('camera_settings', 'black_level',
                                       fallback=-2)
                )
        except (OverflowError, TypeError, ValueError):
            black_level = -2

        if black_level == self.__black_level:
            return black_level

        if black_level <= -2:
            # Was not present. Let's read it from the camera
            # and store it in the settings.
            black_level = self.get_black_level()
            if black_level < 0:
                return -2  # Could not be read
            self.settings.set('camera_settings', 'black_level',
                              str(black_level))
            self.settings.update_file()

        _min, _max = self.get_black_level_limits()
        if black_level < _min or black_level > _max:
            self.emit_error(
                QObjectSettingsErrors.INVALID_SETTINGS,
                'camera_settings/black_level',
                f"{black_level} [out of range ({_min}, {_max})]",
                )
            return -2

        self.__black_level = black_level
        return black_level

    @property
    def supports_trigger_burst(self):
        """Return whether the camera allows triggering multiple frames.
        
        Returns
        -----
        supported : bool
            True if the camera internally supports triggering multiple
            frames, i.e., only one 'trigger_now()' call is necessary to
            deliver all the frames needed.
        """
        return False

    def close(self):
        """Closes the camera. 'For IDS cameras the reference to the object must be destroy, 
        by either going out-of-scope or by explicitly overwriting the variable.' """
        self.stop()
        self._acquiring = False
        self.remote_node_map = None
        self.datastream = None
        self.device = None
        gc.collect()

    def connect_(self):
        """Connect to the camera, and load its settings."""
        try:
            super().connect_()
            return
        except self.exceptions as exc:
            reason = str(exc)
        # The camera was opened, but it did not accept the settings
        self.busy = False
        self.preparing.emit(self.busy)
        self.disconnect_()
        self.emit_error(IDSErrors.DRIVER_ERROR, self.name,
                        'loading the settings', reason)

    @classmethod
    def is_matching_default_settings(cls, obj_info, config, match_exactly):
        """Determine if the default `config` file is for this camera.

        Parameters
        ----------
        obj_info : SettingsInfo or None
            The information that should be used to check `config`.
        config : ConfigParser
            The settings to check.
        match_exactly : bool
            Whether obj_info should be matched exactly.

        Returns
        -------
        sorting_info : tuple
            A tuple that can be used to sort the detected settings.
            Larger values in the tuple indicate a higher degree of
            conformity. The order of the items in the tuple is the
            order of their significance. This return value is used
            to determine the best-matching settings files when
            multiple files are found. An empty tuple signifies that
            `config` does not match the requirements.
        """
        # As imagingsource.py says:
        # Note that we can just return matching here, as we already
        # know that the class matches. The reason for this is that the
        # relevant camera attributes taken from the settings files do
        # not change between the various cameras handled by this class.
        return (1,)

    @classmethod
    def is_matching_user_settings(cls, obj_info, config, match_exactly):
        """Determine if the default `config` file is for this camera.

        Parameters
        ----------
        obj_info : SettingsInfo or None
            The information that should be used to check `config`.
        config : ConfigParser
            The settings to check.
        match_exactly : bool
            Whether obj_info should be matched exactly.

        Returns
        -------
        sorting_info : tuple
            A tuple that can be used to sort the detected settings.
            Larger values in the tuple indicate a higher degree of
            conformity. The order of the items in the tuple is the
            order of their significance. This return value is used
            to determine the best-matching settings files when
            multiple files are found. An empty tuple signifies that
            `config` does not match the requirements.
        """
        super().is_matching_user_settings(obj_info, config, match_exactly)
        camera_name = config.get('camera_settings', 'device_name',
                                 fallback=None)
        if match_exactly:
            return (1,) if camera_name == obj_info.unique_name else ()
        if camera_name is None:
            return ()
        camera_name_re = base.device_name_re(camera_name)
        return (1,) if camera_name_re.match(obj_info.unique_name) else ()


    @classmethod
    def is_settings_for_this_class(cls, config):                               
        """Determine if a `config` file is for this camera.

        Parameters
        ----------
        config : ConfigParser
            The settings to check.

        Returns
        -------
        is_suitable : bool
            True if the settings file is for this camera.
        """
        camera_class = config.get('camera_settings', 'class_name',
                                  fallback=None)
        return cls.__name__ == camera_class

    def get_settings_handler(self):
        """Return a SettingsHandler object for displaying settings.

        Adds:
        - 'camera_settings'/'black_level' (advanced)

        Returns
        -------
        handler : SettingsHandler
            The handler used in a SettingsDialog to display the
            settings of this controller to users.
        """
        base_handler = super().get_settings_handler()
        handler = SettingsHandler(self.settings, show_path_to_config=True)
        handler.add_from_handler(base_handler)

        # pylint: disable=redefined-variable-type
        # Triggered for _widget. While this is true, it is clear what
        # _widget is used for in each portion of filling the handler

        if not self.connected:
            return handler
        if 'black_level' not in self.hardware_supported_features:
            return handler

        # Black level
        _widget = CoercingSpinBox(soft_range=self.get_black_level_limits())
        _widget.setMinimum(0)
        _widget.setAccelerated(True)
        _tip = (
            "<nobr>Dark Level, Black Level, or Brightness is a measure of"
            "</nobr> minimum photon intensity at pixels. Pixels illuminated "
            "with less than this intensity will appear in images as "
            f"having minimum intensity (= {self.intensity_limits[0]}). "
            "Therefore, it determines the lower limit at which image-"
            "intensity histograms are 'cut'."
            )
        handler.add_option('camera_settings', 'black_level',
                           handler_widget=_widget, tooltip=_tip,
                           tags=SettingsTag.ADVANCED,
                           display_name="Dark Level")
        return handler

    def list_devices(self):
        """Return a list of available devices.
        
        Returns
        ------
        devices : list of SettingsInfo
            Information for each of the detected Imaging Source cameras.
            For each item, only .unique_name and .has_hardware_interface
            are set, i.e., there is no .more information.
        """
        present = True
        _initialize_library()
        
        self.device_manager = ids_peak.DeviceManager.Instance()
        self.device_manager.Update()    
        return  [SettingsInfo(name.DisplayName(),   present) for name in self.device_manager.Devices()]
    
    def open(self): 
        """Open the camera device.

        After execution of this method the camera is ready
        to deliver frames.        

        Returns
        -------
        successful : bool
            True if the device was opened successfully.                     

        Emits
        -----
        error_occurred(IDSErrors.DRIVER_ERROR)
            If the camera is there, but cannot be used.
        """
        if self.device is not None:
            return True
        doing = 'connecting'
        try:
            if not self._open_device():
                return False
            self._write_roi(no_roi=True)
            #set the pixelformat for used ids cameras to  monochrome 12 bit, default is monochrome 8 bit
            doing = 'selecting the Mono12 pixel format'
            self.remote_node_map.FindNode("PixelFormat").SetCurrentEntry("Mono12")
            doing = 'being prepared'
            self._detect_hardware_features()
            self._write_roi()
            self._longest_exposure = self._find_longest_exposure()
            return True
        # pylint: disable-next=broad-exception-caught
        except Exception as exc:
            # Do not store exc: its traceback refers to
            # the device, which would then remain open.
            reason = str(exc)
        self.close()
        self.emit_error(IDSErrors.DRIVER_ERROR, self.name, doing, reason)
        return False

    def _detect_hardware_features(self):
        """Set the hardware_supported_features of this very camera."""
        features = type(self).hardware_supported_features
        try:
            self.remote_node_map.FindNode('BlackLevel').Value()
        except self.exceptions:
            # According to the manual, only some models have it
            features = tuple(f for f in features if f != 'black_level')
        self.hardware_supported_features = features

    def _open_device(self):
        """Open the device called self.name, and its datastream.

        Returns
        -------
        found : bool
            Whether there is a device with the right name.

        Raises
        ------
        RuntimeError
            If the device is there, but it cannot be opened.
        """
        _initialize_library()
        self.device_manager = ids_peak.DeviceManager.Instance()
        self.device_manager.Update()
        found = False
        for descriptor in self.device_manager.Devices():
            if descriptor.DisplayName() != self.name:
                continue
            found = True
            if not descriptor.IsOpenable(ids_peak.DeviceAccessType_Control):
                # The same camera may be listed again. This happens
                # if there are multiple ways (i.e., transport layers)
                # to access it.
                continue
            self.device = descriptor.OpenDevice(ids_peak.DeviceAccessType_Control)
            self.remote_node_map = self.device.RemoteDevice().NodeMaps()[0]
            self.datastream = self.device.DataStreams()[0].OpenDataStream()
            return True
        if found:
            raise RuntimeError('It cannot be opened. It is '
                               'probably in use by another program.')
        return False

    @qtc.pyqtSlot()
    @_reports_errors(fallback=-2)
    def get_black_level(self):
        """Return the black level currently set in the camera."""
        return self.remote_node_map.FindNode("BlackLevel").Value()

    @qtc.pyqtSlot()
    @_reports_errors(fallback=None)
    def set_black_level(self):
        """Set the black level in the camera from settings."""
        _level = self.black_level
        if _level <0:
            return
        self.remote_node_map.FindNode("BlackLevel").SetValue(_level)

    @_reports_errors(fallback=(0, 255))
    def get_black_level_limits(self):
        """Return minimum and maximum values for the black level."""
        _black_level_node = self.remote_node_map.FindNode("BlackLevel")
        return _black_level_node.Minimum(), _black_level_node.Maximum()

    def get_binning(self):
        """Return zero, as we do not use the binning of the camera.

        IDS cameras support binning, even in vertical AND horizontal direction.
        Tested IDS Cameras only support a binning_factor of max. 2
        """ 
        return 0

    def get_exposure(self):
        """Return the exposure time in milliseconds set in the camera.

        This is the exposure in the settings
        if the camera has only rounded it.
        """
        exposure = self.remote_node_map.FindNode("ExposureTime").Value() / 1000
        if np.isclose(self.exposure, exposure, **_EXPOSURE_ROUNDING):
            return self.exposure
        return exposure

    def set_exposure(self):
        """Set the exposure time."""
        if self.remote_node_map is None:
            raise RuntimeError("set_exposure, remotenodemap none") 
        if not self.is_running:
            self._switch_off_trigger()

        exposure = self.exposure * 1000  # In microseconds
        frame_rate = 1e6 / (exposure * 1.02)
        node = self.remote_node_map.FindNode("ExposureTime")
        if exposure > node.Maximum():
            # Too long for the current frame rate. According to the
            # manual, the camera should rather reduce this by itself.
            self._set_frame_rate(frame_rate)

        # Exceeds the limits, if at all, only because of round-off
        node.SetValue(min(max(exposure, node.Minimum()), node.Maximum()))

        # The camera never increases the frame rate by itself. This
        # must come last, as the exposure determines the fastest one.
        self._set_frame_rate(frame_rate)

    @_reports_errors(fallback=(0, np.inf))
    def get_exposure_limits(self): 
        """Return the minimum and maximum exposure time supported.
        
        Returns
        ------
        min_exposure, max_exposure : float
            Shortest and longest exposure times in milliseconds
        """
        if self.remote_node_map is None:
            return 0 , np.inf
        else:
            min_exposure_time = self.remote_node_map.FindNode("ExposureTime").Minimum() / 1000
            return min_exposure_time, self._longest_exposure

    def _find_longest_exposure(self):
        """Return the longest exposure (msec) at the slowest frame rate.

        This may be more than the current maximum of the exposure
        time. As it requires changing the frame rate, it should not
        be called while the camera is running.

        Returns
        -------
        longest_exposure : float
            The longest exposure time in milliseconds.
        """
        self._switch_off_trigger()
        rate_node = self.remote_node_map.FindNode("AcquisitionFrameRate")
        old_frame_rate = rate_node.Value()
        self._set_frame_rate(rate_node.Minimum())
        try:
            return self.remote_node_map.FindNode("ExposureTime").Maximum() / 1000
        finally:
            self._set_frame_rate(old_frame_rate)

    def _set_frame_rate(self, frame_rate):
        """Set a frame rate (per second), or the closest one possible."""
        node = self.remote_node_map.FindNode("AcquisitionFrameRate")
        slowest, fastest = node.Minimum(), node.Maximum()
        if slowest >= fastest:
            return  # Fully determined by a long exposure
        if frame_rate > fastest:
            frame_rate = fastest * 0.999
        try:
            node.SetValue(max(frame_rate, slowest))
        except ids_peak.BadAccessException:
            # Not writeable while waiting for triggers
            pass

    def _switch_off_trigger(self):
        """Do not wait for triggers. This also unlocks the frame rate."""
        # TriggerMode concerns only the trigger that is currently
        # selected. This may not be ours, if another program was used.
        # It is switched on again when starting in triggered mode.
        find_node = self.remote_node_map.FindNode
        find_node("TriggerSelector").SetCurrentEntry("ExposureStart")
        find_node("TriggerMode").SetCurrentEntry("Off")

    @_reports_errors(fallback=25.0)
    def get_frame_rate(self):
        """Return the number of frames delivered per second
        
        Returns
        -------
        frame_rate : float
            Number of frames delivered per second.                
        """
        if self.remote_node_map is None:
            return 25.0
        else:
            return self.remote_node_map.FindNode("AcquisitionFrameRate").Value() 

    def get_gain(self):
        """Get the gain in dB from camera.

        Returns
        -------
        gain : float
            Gain in decibel. This is the gain in the
            settings if the camera has only rounded it.

        """
        if self.remote_node_map is None:
            return 1.00
        gain = self.remote_node_map.FindNode("Gain").Value()
        if np.isclose(self.gain, gain, **_GAIN_ROUNDING):
            return self.gain
        return gain
    
    def set_gain(self):
        """Set the gain of the camera in dB."""
        if self.remote_node_map is not None:
            self.remote_node_map.FindNode("Gain").SetValue(self.gain)

    @_reports_errors(fallback=(1, 24.0))
    def get_gain_limits(self):
        """Returns the minimum and maximum gains supported.
        
        Returns
        ------
        min_gain, max_gain : float

        """
        if self.remote_node_map is None:
            return 1,24.0
        else:
            gain_min = self.remote_node_map.FindNode("Gain").Minimum()
            gain_max = self.remote_node_map.FindNode("Gain").Maximum()
            return gain_min , gain_max
    
    def get_mode(self):
        """Return the mode set in the camera.

        Returns:
        -------
        mode : {'live', 'triggered'}
            The mode the camera is operating in.
            Continuous (= live): Images are captured until stopped with the AcquisitionStop command
            SingleFrame (= triggered): One image is captured only when asked by self.trigger_now()
            'triggered' is asynchronous: the camera returns a frame
            only when asked by self.trigger_now().

        Another possible AcquisitionMode IDS camera can use is MultiFrame (tested cameras can't support this mode)
        MultiFrame: Number of images specified by AcquisitionFrameCount is captured. only supported by uEye+ cameras (GV and U3 models)
        """
        return 'triggered' if self.remote_node_map.FindNode("AcquisitionMode").CurrentEntry().SymbolicValue() != "Continuous" else "live"

    def set_mode(self):
        """Set the camera mode"""
        if self.mode == "triggered" and self.device is not None:
            self.remote_node_map.FindNode("AcquisitionMode").SetCurrentEntry("SingleFrame")
            
        else:
            self._switch_off_trigger()
            self.remote_node_map.FindNode("AcquisitionMode").SetCurrentEntry("Continuous") 

    def get_n_frames(self):
        """Return zero as the camera does not support frame averaging."""
        return 0
    
    def get_roi(self):
        """Return the region of interest set in the camera.

        Returns
        -------
        tuple
            The settings of the region of interest. If the camera
            supports hardware ROI, this method returns:
            roi_x, roi_y : int
                Coordinates of the top-left pixel. Zero is the
                topmost/leftmost pixel.
            roi_width, roi_height : int
                Width and height of the region of interest in pixels

            If the camera was lost, this is the last region of interest
            that was set: the CameraViewer stores the return value in
            the settings file also when resetting the ROI has failed.
        """
        if self.remote_node_map is None:
            return self._last_roi
        try:
            return tuple(self.remote_node_map.FindNode(node).Value()
                         for node in ("OffsetX", "OffsetY", "Width", "Height"))
        except self.exceptions as exc:
            if not self.connected:
                raise  # Will be reported by connect_
            self.emit_error(IDSErrors.DRIVER_ERROR, self.name,
                            'reading the ROI', exc)
            return self._last_roi

    def set_roi(self,no_roi =False):
        """Set up region of interest in the camera
        
        Parameters
        -----------
        no_roi : bool, optional
            If True, set the ROI to the full size of the sensor rather
            than using the value from the settings. Default is True.

        Emits
        -----
        error_occurred(DeviceABCErrors.DEVICE_NOT_FOUND)
            If no_roi, and the camera is not connected.
        error_occurred(IDSErrors.DRIVER_ERROR)
            If no_roi, and the camera reports an error.
        """
        if not no_roi:
            # Errors are reported by connect_
            self._write_roi()
            return

        # This comes from the CameraViewer, which does not handle errors
        if not self.connected:
            self.emit_error(DeviceABCErrors.DEVICE_NOT_FOUND, self.name)
            return
        try:
            self._write_roi(no_roi=True)
        except self.exceptions as exc:
            self.emit_error(IDSErrors.DRIVER_ERROR, self.name,
                            'resetting the ROI', exc)

    def _write_roi(self, no_roi=False):
        """Set up the region of interest without handling errors."""
        if self.remote_node_map is None:
            raise RuntimeError("remote_node_map is none")
        
        if no_roi:      
            roi = (0, 0, *self._get_largest_roi_size())
        else:
            roi = self.roi
        roi_x, roi_y, roi_width, roi_height = roi
        
        # The old offsets limit the width and height that can be set
        self.remote_node_map.FindNode("OffsetX").SetValue(0)
        self.remote_node_map.FindNode("OffsetY").SetValue(0)
        self.remote_node_map.FindNode("Width").SetValue(roi_width)
        self.remote_node_map.FindNode("Height").SetValue(roi_height)
        self.remote_node_map.FindNode("OffsetX").SetValue(roi_x)
        self.remote_node_map.FindNode("OffsetY").SetValue(roi_y)
        self._last_roi = roi

    @_reports_errors(fallback=((0, 0), (1936, 1216), (2, 2), (2, 2)))
    def get_roi_size_limits(self):
        """Return minimum, maximum and granularity of the ROI.

        Returns
        -------
        roi_min : tuple
            Two elements, both integers, corresponding to the
            minimum width and minimum height
        roi_max : tuple
            Two elements, both integers, corresponding to the
            maximum width and maximum height
        roi_increments : tuple
            Two elements, both integers, corresponding to the
            minimum allowed increments for width and height of
            the region of interest
        roi_offset_increments : tuple
            Two elements, both integers, corresponding to the
            minimum allowed increments for the horizontal and
            vertical position of the roi.
        """
        if self.remote_node_map is None:
            return (0,0), (1936,1216), (2,2),(2,2)
        else:
            roi_min = (self.remote_node_map.FindNode("Width").Minimum(), self.remote_node_map.FindNode("Height").Minimum())
            roi_max = self._get_largest_roi_size()

            roi_increments = (self.remote_node_map.FindNode("Width").Increment(), self.remote_node_map.FindNode("Height").Increment())
            roi_offset_increments = (self.remote_node_map.FindNode("OffsetX").Increment(), self.remote_node_map.FindNode("OffsetY").Increment())

            return roi_min, roi_max, roi_increments, roi_offset_increments

    def _get_largest_roi_size(self):
        """Return the width and height of the ROI without any offset."""
        find_node = self.remote_node_map.FindNode
        try:
            return (find_node('WidthMax').Value(),
                    find_node('HeightMax').Value())
        except self.exceptions:
            # This model does not have these nodes. The maximum
            # of Width/Height is what is left after the offset.
            return (find_node('Width').Maximum()
                    + find_node('OffsetX').Value(),
                    find_node('Height').Maximum()
                    + find_node('OffsetY').Value())

    def reset(self):
        """Reset the camera to FACTORY default settings."""
        self.remote_node_map.FindNode("ResetToFactoryDefaults").Execute()
        self.remote_node_map.FindNode("ResetToFactoryDefaults").WaitUntilDone()

    def set_callback(self, on_frame_ready):
        """Pass a frame-ready callback to the camera driver.

        If the camera does not support having a callback function,
        a similar behavior can be obtained using an appropriate
        pyqtSignal, emitted as soon as a frame has been acquired.

        Parameters
        ----------  
        on_frame_ready : callable
            The function that will be called by the camera each time
            a new frame arrives. The callback should only care of
            converting the data from the camera into a numpy.array
            of appropriate shape and data type, then emitting a
            frame_ready signal carrying the array. It must be able
            to take a reference to self as part of its arguments:
            It may do so either taking self directly or taking
            self.process_info (.camera is a reference to self).
            It can then access methods of the driver via self.driver.

        Returns
        -------
        None
        """
        return

    @qtc.pyqtSlot()
    @qtc.pyqtSlot(object)
    def start(self, *_):
        """Start the camera in self.mode, after connecting it if needed.

        Returns
        -------
        None.

        Emits
        -----
        error_occurred(DeviceABCErrors.DEVICE_NOT_FOUND)
            If the camera is not connected, and it cannot be.
        error_occurred(IDSErrors.DRIVER_ERROR)
            If the camera cannot be started. It is then disconnected.
        """        
        if not self.connected:
            # The main window keeps cameras that were lost, or that could
            # not be connected. When they are selected again, it only calls
            # this method. Hence, we would never notice that they are back.
            self.connect_()
        if not self.connected:
            return  # Already reported

        try:
            self._start_acquisition()
        except self.exceptions as exc:
            reason = str(exc)
        else:
            self._acquiring = True
            self.started.emit()
            return
        self._acquiring = True  # Otherwise, .stop() does nothing
        self.disconnect_()
        self.emit_error(IDSErrors.DRIVER_ERROR, self.name,
                        'starting', reason)

    def _start_acquisition(self):
        """Prepare for frames, and also request them if in live mode."""
        if self._stop_live_thread():
            # Was already running. Acquisition is started again below.
            self._stop_acquisition()

        super().start()
        if self.mode == "triggered":            
            self.revoke_buffer()
            self.alloc_buffer()            
            self.n_frames_done = 0  
            self.init_software_trigger()
            self.datastream.StartAcquisition()

        elif self.mode == "live":
            self.revoke_buffer()
            self.alloc_buffer()

            self._switch_off_trigger()
            self.remote_node_map.FindNode("AcquisitionMode").SetCurrentEntry("Continuous")

            self.datastream.StartAcquisition()
            self.remote_node_map.FindNode("AcquisitionStart").Execute()

            self._live_thread = qtc.QThread()
            self._live_worker = LiveWorker(
                self, self.datastream,
                int(_LIVE_TIMEOUT + 2 * self.frame_interval)
                )
            self._live_worker.moveToThread(self._live_thread)

            self._live_thread.started.connect(self._live_worker.run)
            self._live_worker.frame_ready.connect(self.frame_ready.emit)
            self._live_worker.error_occurred.connect(self._on_live_error)
            self._live_thread.start()       

    @qtc.pyqtSlot(tuple)
    def _on_live_error(self, error):
        """Release the camera, as it does not deliver frames anymore."""
        if self.sender() is not self._live_worker:
            # We have already been stopped in the meantime
            return
        self.disconnect_()
        self.error_occurred.emit(error)

    @qtc.pyqtSlot()
    def stop(self):
        """Stop the camera."""
        if not super().stop():
            # No need to stop, or cannot stop yet
            return False
        self._stop_live_thread()

        # CameraABC has shut down already. We must go on till the end, as
        # others wait for the stopped signal. There is no need to report
        # errors: the camera is either gone, or was not acquiring anymore.
        if self.remote_node_map is not None:
            with suppress(Exception):
                self._stop_acquisition()
        if self.datastream is not None:
            with suppress(Exception):
                self.revoke_buffer()  # Also stops the datastream
        self._acquiring = False
        self.stopped.emit()
        return True

    def _stop_acquisition(self):
        """Tell the camera to stop, and wait until it has done so.

        The camera completes the current image before stopping. Until
        then, one cannot set, e.g., the ROI, or whether to use triggers.
        """
        command = self.remote_node_map.FindNode("AcquisitionStop")
        command.Execute()
        # By default, this would give up already after 500 ms
        command.WaitUntilDone(int(_STOP_TIMEOUT + self.frame_interval))

    def _stop_live_thread(self):
        """Stop the thread that receives live frames.

        Returns
        -------
        was_running : bool
            Whether there was any thread to stop.
        """
        if self._live_thread is None:
            return False
        self._live_thread.quit()
        self._live_worker.stop()
        self._live_thread.wait()
        self._live_thread = None
        self._live_worker = None
        return True

    @qtc.pyqtSlot()
    def trigger_now(self):
        """Start acquiring one (or more) frames now.

        Returns
        -------
        successfully_triggered : bool
            True if the camera was successfully triggered.

        Emits
        -----
        error_occurred(DeviceABCErrors.DEVICE_NOT_FOUND)
            If the camera is not connected.
        error_occurred(CameraErrors.UNSUPPORTED_OPERATION)
            If the camera is not in triggered mode.
        error_occurred(CameraErrors.TIMEOUT)
            If the frame does not arrive.
        error_occurred(IDSErrors.DRIVER_ERROR)
            If the camera was not started, or if it reports
            any other error.
        """
        if not self.connected:
            self.emit_error(DeviceABCErrors.DEVICE_NOT_FOUND, self.name)
            return False
        if self.mode == 'triggered' and not self.is_running:
            # Do not wait for a frame that will not arrive. This would
            # also turn the camera .busy, and .stop() would not help.
            self.emit_error(IDSErrors.DRIVER_ERROR, self.name,
                            'acquiring a frame', 'It was not started')
            return False

        timeout = _TRIGGER_TIMEOUT
        try:
            if not super().trigger_now():
                return False
            timeout += self.exposure + self.frame_interval + self.extra_delay
            for _ in range(_MAX_TRIGGERS):
                image = self._acquire_triggered_frame(int(timeout))
                if image is not None:
                    break
        except ids_peak.TimeoutException:
            self._abort_acquisition()
            self.emit_error(CameraErrors.TIMEOUT, self.name,
                            round(timeout / 1000, 1))
            return False
        except self.exceptions as exc:
            self._abort_acquisition()
            self.emit_error(IDSErrors.DRIVER_ERROR, self.name,
                            'acquiring a frame', exc)
            return False
        if image is None:
            self._abort_acquisition()
            self.emit_error(IDSErrors.DRIVER_ERROR, self.name,
                            'acquiring a frame', 'All frames are incomplete')
            return False

        # Emit only now that the camera is ready for the next trigger:
        # CameraABC directly calls this method again if there are more
        # frames to be averaged.
        self.frame_ready.emit(image)
        return True

    def _abort_acquisition(self):
        """Give up on frames that were requested but will not arrive.

        Otherwise, it would be impossible to .stop() after
        a failed .trigger_now(), as this waits for them.

        The camera remains .busy till it is stopped, as turning
        "not busy" would signal that an image was acquired.
        """
        # CameraABC offers no other way to do this. TestTriggeredMode
        # fails if any of these private attributes is renamed there.
        # pylint: disable=protected-access,no-member
        self._CameraABC__timeout.stop()
        if self.n_frames_done:
            # Only the last processor misses frames. Do not remove the
            # reference to it, as it may be processing other frames.
            processor = self._CameraABC__image_processors[-1]
            base.safe_disconnect(self._CameraABC__process_frame,
                                 processor.process_frame)
            processor.busy = False
        self.n_frames_done = 0

    def _acquire_triggered_frame(self, timeout):
        """Return one frame after triggering the camera.

        The camera is ready to be triggered again when this
        method returns, also in case of errors.

        Parameters
        ----------
        timeout : int
            How long to wait for the frame, in milliseconds.

        Returns
        -------
        image : numpy.ndarray or None
            A copy of the frame acquired. None if some data is missing.
        """
        find_node = self.remote_node_map.FindNode

        # Lock writable nodes, which could influence
        # the payload size during acquisition.
        find_node('TLParamsLocked').SetValue(1)
        try:
            for command in ('AcquisitionStart', 'TriggerSoftware'):
                find_node(command).Execute()
                find_node(command).WaitUntilDone()
            buffer = self._wait_for_buffer(timeout)
            try:
                if buffer.IsIncomplete():
                    return None
                return self._process_ids_mono12_buffer(buffer)
            finally:
                self.datastream.QueueBuffer(buffer)
        finally:
            try:
                find_node('AcquisitionStop').Execute()
                find_node('AcquisitionStop').WaitUntilDone()
            finally:
                find_node('TLParamsLocked').SetValue(0)

    def _wait_for_buffer(self, timeout):
        """Return the buffer that was triggered."""
        for _ in range(_MAX_ABORTS - 1):
            # May be left over from stopping the live mode. See LiveWorker.
            with suppress(ids_peak.AbortedException):
                return self.datastream.WaitForFinishedBuffer(timeout)
        return self.datastream.WaitForFinishedBuffer(timeout)

    def _process_ids_mono12_buffer(self,buffer):
        """Converts buffer(Mono12) to a Mono16 image.

        Parameter
        --------
        buffer: The buffer containing the acquired frame
        --------
        Emits
        image_2d: Mono16
        """
        width = buffer.Width()
        height = buffer.Height()
        size = buffer.Size()
        ptr_address = int(buffer.BasePtr())
        buffer_bytes = ctypes.string_at(ptr_address,size)

        # The image may be followed by other data (called chunks)
        raw_data = np.frombuffer(buffer_bytes, dtype='<u2',
                                 count=width*height)
        image_2d = raw_data.reshape((height, width))
        return image_2d <<4

    def init_software_trigger(self):
        """Initialize the software Trigger.
        Sets the TriggerSelector to ExposureStart, the TriggerMode to On and the TriggerSource to Software.
        """    
        self.remote_node_map.FindNode("TriggerSelector").SetCurrentEntry("ExposureStart")
        self.remote_node_map.FindNode("TriggerMode").SetCurrentEntry("On")
        self.remote_node_map.FindNode("TriggerSource").SetCurrentEntry("Software")


    def alloc_buffer(self):
        """Allocates the buffer, needed for start()"""
        
        #Buffer size
        payload_size = self.remote_node_map.FindNode("PayloadSize").Value()

        #Number of minimum required buffers
        if self.datastream.NumBuffersAnnouncedMinRequired() >=3:
            self.num_buffers_min_required = self.datastream.NumBuffersAnnouncedMinRequired()
        else:
            self.num_buffers_min_required = 3

        #Allocate buffers
        for _ in range(self.num_buffers_min_required):
            buffer = self.datastream.AllocAndAnnounceBuffer(payload_size)
            self.datastream.QueueBuffer(buffer)
        
    def revoke_buffer(self):
        """Revokes the buffer, needed for stop()"""
        
        #stop and flush the datastream
        if self.datastream.IsGrabbing():
            self.datastream.StopAcquisition(ids_peak.AcquisitionStopMode_Kill)
            
        # Remove buffers from any associated queue
        self.datastream.Flush(ids_peak.DataStreamFlushMode_DiscardAll)

        #Clear all old buffers
        for buffer in self.datastream.AnnouncedBuffers():
            self.datastream.RevokeBuffer(buffer)