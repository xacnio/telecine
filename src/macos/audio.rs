//! Sound sources on macOS: the system and programs through ScreenCaptureKit,
//! microphones through their audio units, and playback devices through a
//! process tap on an aggregate device (macOS 14.2 or later).

#![allow(non_upper_case_globals, non_snake_case)]

use std::ffi::{c_char, c_void, CStr, CString};
use std::sync::mpsc::{self, Sender};

use objc2::rc::Retained;
use objc2::runtime::{AnyClass, AnyObject};
use objc2::msg_send;
use objc2_foundation::{NSArray, NSString};

use super::capture::{Capture, Heard};
use super::ffi::{self, check, Cf, CFTypeRef, OSStatus};
use crate::audio_input::{AudioDevice, AudioSource};
use crate::clock::now_hns;
use crate::error::{Error, Result};
use crate::resample::Resampler;
use crate::session::{AudioChunk, Opened};

type AudioObjectID = u32;

const fn fourcc(code: &[u8; 4]) -> u32 {
    u32::from_be_bytes(*code)
}

#[repr(C)]
struct PropertyAddress {
    selector: u32,
    scope: u32,
    element: u32,
}

#[repr(C)]
struct ComponentDescription {
    kind: u32,
    sub_kind: u32,
    manufacturer: u32,
    flags: u32,
    flags_mask: u32,
}

#[repr(C)]
struct RenderCallback {
    proc_: unsafe extern "C" fn(*mut c_void, *mut u32, *const TimeStamp, u32, u32, *mut ffi::AudioBufferList<1>) -> OSStatus,
    refcon: *mut c_void,
}

/// `AudioTimeStamp`.
#[repr(C)]
struct TimeStamp {
    sample_time: f64,
    host_time: u64,
    rate_scalar: f64,
    word_clock_time: u64,
    smpte: [u8; 24],
    flags: u32,
    reserved: u32,
}

#[repr(C)]
struct Timebase {
    numer: u32,
    denom: u32,
}

const kAudioObjectSystemObject: AudioObjectID = 1;
const kAudioHardwarePropertyDevices: u32 = fourcc(b"dev#");
const kAudioHardwarePropertyDefaultInputDevice: u32 = fourcc(b"dIn ");
const kAudioHardwarePropertyDefaultOutputDevice: u32 = fourcc(b"dOut");
const kAudioHardwarePropertyTranslateUIDToDevice: u32 = fourcc(b"uidd");
const kAudioDevicePropertyDeviceUID: u32 = fourcc(b"uid ");
const kAudioObjectPropertyName: u32 = fourcc(b"lnam");
const kAudioDevicePropertyStreamConfiguration: u32 = fourcc(b"slay");
const kAudioDevicePropertyNominalSampleRate: u32 = fourcc(b"nsrt");
const kAudioTapPropertyUID: u32 = fourcc(b"tuid");
const kAudioObjectPropertyScopeGlobal: u32 = fourcc(b"glob");
const kAudioObjectPropertyScopeInput: u32 = fourcc(b"inpt");
const kAudioObjectPropertyScopeOutput: u32 = fourcc(b"outp");
const kAudioUnitType_Output: u32 = fourcc(b"auou");
const kAudioUnitSubType_HALOutput: u32 = fourcc(b"ahal");
const kAudioUnitManufacturer_Apple: u32 = fourcc(b"appl");
const kAudioOutputUnitProperty_EnableIO: u32 = 2003;
const kAudioOutputUnitProperty_CurrentDevice: u32 = 2000;
const kAudioOutputUnitProperty_SetInputCallback: u32 = 2005;
const kAudioUnitProperty_StreamFormat: u32 = 8;
const kAudioUnitScope_Global: u32 = 0;
const kAudioUnitScope_Input: u32 = 1;
const kAudioUnitScope_Output: u32 = 2;

#[link(name = "CoreAudio", kind = "framework")]
unsafe extern "C" {
    fn AudioObjectGetPropertyDataSize(
        object: AudioObjectID,
        address: *const PropertyAddress,
        qualifier_size: u32,
        qualifier: *const c_void,
        size: *mut u32,
    ) -> OSStatus;
    fn AudioObjectGetPropertyData(
        object: AudioObjectID,
        address: *const PropertyAddress,
        qualifier_size: u32,
        qualifier: *const c_void,
        size: *mut u32,
        data: *mut c_void,
    ) -> OSStatus;
    fn AudioHardwareCreateAggregateDevice(description: CFTypeRef, device: *mut AudioObjectID) -> OSStatus;
    fn AudioHardwareDestroyAggregateDevice(device: AudioObjectID) -> OSStatus;
}

#[link(name = "AudioToolbox", kind = "framework")]
unsafe extern "C" {
    fn AudioComponentFindNext(component: *mut c_void, description: *const ComponentDescription) -> *mut c_void;
    fn AudioComponentInstanceNew(component: *mut c_void, instance: *mut *mut c_void) -> OSStatus;
    fn AudioComponentInstanceDispose(instance: *mut c_void) -> OSStatus;
    fn AudioUnitInitialize(unit: *mut c_void) -> OSStatus;
    fn AudioUnitUninitialize(unit: *mut c_void) -> OSStatus;
    fn AudioUnitSetProperty(unit: *mut c_void, id: u32, scope: u32, element: u32, data: *const c_void, size: u32) -> OSStatus;
    fn AudioOutputUnitStart(unit: *mut c_void) -> OSStatus;
    fn AudioOutputUnitStop(unit: *mut c_void) -> OSStatus;
    fn AudioUnitRender(
        unit: *mut c_void,
        flags: *mut u32,
        timestamp: *const TimeStamp,
        bus: u32,
        frames: u32,
        data: *mut ffi::AudioBufferList<1>,
    ) -> OSStatus;
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFStringGetCString(string: CFTypeRef, buffer: *mut c_char, size: isize, encoding: u32) -> u8;
}

unsafe extern "C" {
    fn mach_timebase_info(info: *mut Timebase) -> i32;
}

/// Reads property `selector` of `object` into `out`, `size` bytes at most;
/// returns the bytes read.
fn property(object: AudioObjectID, selector: u32, scope: u32, qualifier: &[u8], out: *mut c_void, size: u32) -> Option<u32> {
    let address = PropertyAddress { selector, scope, element: 0 };
    let mut size = size;
    // SAFETY: `out` holds `size` bytes; the qualifier is passed as given.
    let status = unsafe {
        AudioObjectGetPropertyData(object, &address, qualifier.len() as u32, qualifier.as_ptr().cast(), &mut size, out)
    };
    (status == 0).then_some(size)
}

fn u32_property(object: AudioObjectID, selector: u32, scope: u32) -> Option<u32> {
    let mut value = 0u32;
    property(object, selector, scope, &[], (&raw mut value).cast(), 4).map(|_| value)
}

/// A CFString property, as text.
fn string_property(object: AudioObjectID, selector: u32) -> Option<String> {
    let mut value: CFTypeRef = std::ptr::null();
    property(object, selector, kAudioObjectPropertyScopeGlobal, &[], (&raw mut value).cast(), size_of::<CFTypeRef>() as u32)?;
    let value = Cf::owned(value)?;
    cf_text(value.0)
}

fn cf_text(string: CFTypeRef) -> Option<String> {
    let mut buffer = vec![0 as c_char; 1024];
    // SAFETY: A live string and a buffer of the size given.
    let ok = unsafe { CFStringGetCString(string, buffer.as_mut_ptr(), buffer.len() as isize, ffi::kCFStringEncodingUTF8) };
    // SAFETY: The call wrote a terminated string.
    (ok != 0).then(|| unsafe { CStr::from_ptr(buffer.as_ptr()) }.to_string_lossy().into_owned())
}

/// Channels a device has in `scope`.
fn channels(device: AudioObjectID, scope: u32) -> u32 {
    let address = PropertyAddress { selector: kAudioDevicePropertyStreamConfiguration, scope, element: 0 };
    let mut size = 0u32;
    // SAFETY: A size query.
    if unsafe { AudioObjectGetPropertyDataSize(device, &address, 0, std::ptr::null(), &mut size) } != 0 || size < 8 {
        return 0;
    }
    // An `AudioBufferList`: a count, then buffers of 16 bytes whose second
    // field is their channel count.
    let mut list = vec![0u64; (size as usize).div_ceil(8)];
    let Some(got) = property(device, kAudioDevicePropertyStreamConfiguration, scope, &[], list.as_mut_ptr().cast(), size) else {
        return 0;
    };
    let bytes: Vec<u8> = list.iter().flat_map(|w| w.to_ne_bytes()).take(got as usize).collect();
    let count = u32::from_ne_bytes(bytes[..4].try_into().unwrap()) as usize;
    (0..count)
        .filter_map(|i| bytes.get(8 + i * 16..12 + i * 16))
        .map(|b| u32::from_ne_bytes(b.try_into().unwrap()))
        .sum()
}

/// The playback devices and the microphones, by their unique ids. A device
/// with both comes twice.
pub fn audio_devices() -> Result<Vec<AudioDevice>> {
    let address = PropertyAddress { selector: kAudioHardwarePropertyDevices, scope: kAudioObjectPropertyScopeGlobal, element: 0 };
    let mut size = 0u32;
    // SAFETY: A size query.
    check(
        unsafe { AudioObjectGetPropertyDataSize(kAudioObjectSystemObject, &address, 0, std::ptr::null(), &mut size) },
        "Listing sound devices",
    )?;
    let mut ids = vec![0 as AudioObjectID; size as usize / 4];
    property(kAudioObjectSystemObject, kAudioHardwarePropertyDevices, kAudioObjectPropertyScopeGlobal, &[], ids.as_mut_ptr().cast(), size)
        .ok_or(Error::Os { context: "Listing sound devices", message: "no device list".into() })?;
    let default_in = u32_property(kAudioObjectSystemObject, kAudioHardwarePropertyDefaultInputDevice, kAudioObjectPropertyScopeGlobal);
    let default_out = u32_property(kAudioObjectSystemObject, kAudioHardwarePropertyDefaultOutputDevice, kAudioObjectPropertyScopeGlobal);
    let mut out = Vec::new();
    for id in ids {
        let (Some(uid), name) = (string_property(id, kAudioDevicePropertyDeviceUID), string_property(id, kAudioObjectPropertyName)) else {
            continue;
        };
        let name = name.unwrap_or_else(|| uid.clone());
        if channels(id, kAudioObjectPropertyScopeOutput) > 0 {
            out.push(AudioDevice { id: uid.clone(), name: name.clone(), input: false, default: default_out == Some(id) });
        }
        if channels(id, kAudioObjectPropertyScopeInput) > 0 {
            out.push(AudioDevice { id: uid, name, input: true, default: default_in == Some(id) });
        }
    }
    Ok(out)
}

/// The device with unique id `uid`.
fn device_of(uid: &str) -> Result<AudioObjectID> {
    let text = CString::new(uid).map_err(|_| Error::Unsupported(format!("no sound device \"{uid}\"")))?;
    let string = Cf::string(&text);
    let mut device = 0u32;
    property(
        kAudioObjectSystemObject,
        kAudioHardwarePropertyTranslateUIDToDevice,
        kAudioObjectPropertyScopeGlobal,
        // SAFETY: The qualifier is the CFString's pointer.
        unsafe { std::slice::from_raw_parts((&raw const string.0).cast::<u8>(), size_of::<CFTypeRef>()) },
        (&raw mut device).cast(),
        4,
    );
    if device == 0 {
        return Err(Error::Unsupported(format!("no sound device \"{uid}\"")));
    }
    Ok(device)
}

/// Opens `source` as interleaved stereo at `rate`.
pub(crate) fn open_audio(source: &AudioSource, rate: u32, exclude_own: bool) -> Result<Opened> {
    let (tx, rx) = mpsc::channel();
    let keep: Box<dyn Send> = match source {
        AudioSource::System => Box::new(Capture::sound(Heard::System, rate, exclude_own, tx)?),
        AudioSource::Process(pid) => Box::new(Capture::sound(Heard::Programs(*pid), rate, false, tx)?),
        AudioSource::SystemExcept(pid) => Box::new(Capture::sound(Heard::AllBut(*pid), rate, false, tx)?),
        AudioSource::Microphone(id) => {
            let device = match id {
                Some(uid) => device_of(uid)?,
                None => u32_property(kAudioObjectSystemObject, kAudioHardwarePropertyDefaultInputDevice, kAudioObjectPropertyScopeGlobal)
                    .filter(|&d| d != 0)
                    .ok_or_else(|| Error::Unsupported("no microphone".into()))?,
            };
            Box::new(Input::open(device, 0, rate, tx)?)
        }
        AudioSource::Playback(uid) => Box::new(Tap::open(uid, rate, tx)?),
    };
    Ok(Opened { rx, keep })
}

/// What the input callback works with.
struct State {
    unit: *mut c_void,
    tx: Sender<AudioChunk>,
    channels: usize,
    /// Leading channels left out.
    skip: usize,
    resampler: Option<Resampler>,
    /// Interleaved as the device gives it.
    buffer: Vec<f32>,
    stereo: Vec<f32>,
    resampled: Vec<f32>,
    /// The recording clock minus the host clock, and the host tick's length.
    offset: i64,
    timebase: (u64, u64),
}

/// A device's input through its audio unit, resampled to the recording's
/// rate as stereo.
struct Input {
    unit: *mut c_void,
    state: *mut State,
}

// SAFETY: The unit is started and stopped from one thread at a time; the
// state is only touched by the callback until the unit is disposed.
unsafe impl Send for Input {}

unsafe extern "C" fn arrived(
    refcon: *mut c_void,
    flags: *mut u32,
    timestamp: *const TimeStamp,
    bus: u32,
    frames: u32,
    _: *mut ffi::AudioBufferList<1>,
) -> OSStatus {
    // SAFETY: The state lives until the unit is disposed; the unit renders
    // into a buffer of the size given.
    unsafe {
        let state = &mut *(refcon as *mut State);
        let samples = frames as usize * state.channels;
        state.buffer.resize(samples, 0.0);
        let mut list = ffi::AudioBufferList::<1> {
            mNumberBuffers: 1,
            mBuffers: [ffi::AudioBuffer {
                mNumberChannels: state.channels as u32,
                mDataByteSize: (samples * 4) as u32,
                mData: state.buffer.as_mut_ptr().cast(),
            }],
        };
        let status = AudioUnitRender(state.unit, flags, timestamp, bus, frames, &mut list);
        if status != 0 {
            return status;
        }
        state.stereo.clear();
        for frame in state.buffer.chunks_exact(state.channels) {
            let frame = &frame[state.skip.min(state.channels - 1)..];
            let right = frame.get(1).copied().unwrap_or(frame[0]);
            state.stereo.extend_from_slice(&[frame[0], right]);
        }
        let (numer, denom) = state.timebase;
        let host = ((*timestamp).host_time as u128 * numer as u128 / denom.max(1) as u128 / 100) as i64;
        let at = if (*timestamp).host_time == 0 { now_hns() } else { host + state.offset };
        let pcm = match &mut state.resampler {
            Some(resampler) => {
                state.resampled.clear();
                resampler.process(&state.stereo, &mut state.resampled);
                state.resampled.clone()
            }
            None => state.stereo.clone(),
        };
        if !pcm.is_empty() {
            let _ = state.tx.send(AudioChunk { at, pcm });
        }
        0
    }
}

impl Input {
    /// Reads `device`, leaving out its first `skip` channels.
    fn open(device: AudioObjectID, skip: usize, rate: u32, tx: Sender<AudioChunk>) -> Result<Self> {
        let description = ComponentDescription {
            kind: kAudioUnitType_Output,
            sub_kind: kAudioUnitSubType_HALOutput,
            manufacturer: kAudioUnitManufacturer_Apple,
            flags: 0,
            flags_mask: 0,
        };
        let mut timebase = Timebase { numer: 1, denom: 1 };
        // SAFETY: Fills the struct.
        unsafe { mach_timebase_info(&mut timebase) };
        let channels = channels(device, kAudioObjectPropertyScopeInput).max(1) as usize;
        let mut device_rate = 0f64;
        property(device, kAudioDevicePropertyNominalSampleRate, kAudioObjectPropertyScopeGlobal, &[], (&raw mut device_rate).cast(), 8);
        let device_rate = if device_rate > 0.0 { device_rate.round() as u32 } else { rate };
        // SAFETY: AudioToolbox calls with values of the sizes given; the state
        // lives until the unit is disposed.
        unsafe {
            let component = AudioComponentFindNext(std::ptr::null_mut(), &description);
            let mut unit = std::ptr::null_mut();
            if component.is_null() || AudioComponentInstanceNew(component, &mut unit) != 0 || unit.is_null() {
                return Err(Error::Unsupported("no sound input unit".into()));
            }
            let state = Box::into_raw(Box::new(State {
                unit,
                tx,
                channels,
                skip,
                resampler: (device_rate != rate).then(|| Resampler::new(device_rate, rate, 2)),
                buffer: Vec::new(),
                stereo: Vec::new(),
                resampled: Vec::new(),
                offset: now_hns() - ffi::host_now(),
                timebase: (timebase.numer as u64, timebase.denom as u64),
            }));
            let this = Self { unit, state };
            let set = |id: u32, scope: u32, element: u32, data: *const c_void, size: usize, what: &'static str| {
                check(AudioUnitSetProperty(unit, id, scope, element, data, size as u32), what)
            };
            let (on, off) = (1u32, 0u32);
            set(kAudioOutputUnitProperty_EnableIO, kAudioUnitScope_Input, 1, (&raw const on).cast(), 4, "Opening the sound input")?;
            set(kAudioOutputUnitProperty_EnableIO, kAudioUnitScope_Output, 0, (&raw const off).cast(), 4, "Opening the sound input")?;
            set(kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, 0, (&raw const device).cast(), 4, "Choosing the sound device")?;
            let format = ffi::AudioStreamBasicDescription {
                mSampleRate: device_rate as f64,
                mFormatID: ffi::kAudioFormatLinearPCM,
                mFormatFlags: ffi::kAudioFormatFlagIsFloat | ffi::kAudioFormatFlagIsPacked,
                mBytesPerPacket: 4 * channels as u32,
                mFramesPerPacket: 1,
                mBytesPerFrame: 4 * channels as u32,
                mChannelsPerFrame: channels as u32,
                mBitsPerChannel: 32,
                mReserved: 0,
            };
            set(
                kAudioUnitProperty_StreamFormat,
                kAudioUnitScope_Output,
                1,
                (&raw const format).cast(),
                size_of::<ffi::AudioStreamBasicDescription>(),
                "Setting the sound format",
            )?;
            let callback = RenderCallback { proc_: arrived, refcon: state.cast() };
            set(
                kAudioOutputUnitProperty_SetInputCallback,
                kAudioUnitScope_Global,
                0,
                (&raw const callback).cast(),
                size_of::<RenderCallback>(),
                "Opening the sound input",
            )?;
            check(AudioUnitInitialize(unit), "Opening the sound input")?;
            check(AudioOutputUnitStart(unit), "Starting the sound input")?;
            Ok(this)
        }
    }
}

impl Drop for Input {
    fn drop(&mut self) {
        // SAFETY: Made in `open`; the unit stops before the state goes.
        unsafe {
            AudioOutputUnitStop(self.unit);
            AudioUnitUninitialize(self.unit);
            AudioComponentInstanceDispose(self.unit);
            drop(Box::from_raw(self.state));
        }
    }
}

/// What a playback device plays, through a process tap on it in a private
/// aggregate device, read like an input.
struct Tap {
    input: Option<Input>,
    aggregate: AudioObjectID,
    tap: AudioObjectID,
    destroy: unsafe extern "C" fn(AudioObjectID) -> OSStatus,
}

impl Tap {
    fn open(uid: &str, rate: u32, tx: Sender<AudioChunk>) -> Result<Self> {
        let old = || Error::Unsupported("recording a playback device needs macOS 14.2 or later".into());
        type Create = unsafe extern "C" fn(*mut AnyObject, *mut AudioObjectID) -> OSStatus;
        type Destroy = unsafe extern "C" fn(AudioObjectID) -> OSStatus;
        // SAFETY: Looked up by name, as older systems lack them.
        let (create, destroy) = unsafe {
            let create = ffi::dlsym(ffi::RTLD_DEFAULT, c"AudioHardwareCreateProcessTap".as_ptr());
            let destroy = ffi::dlsym(ffi::RTLD_DEFAULT, c"AudioHardwareDestroyProcessTap".as_ptr());
            if create.is_null() || destroy.is_null() {
                return Err(old());
            }
            (std::mem::transmute::<*mut c_void, Create>(create), std::mem::transmute::<*mut c_void, Destroy>(destroy))
        };
        let class = AnyClass::get(c"CATapDescription").ok_or_else(old)?;
        // The device's own inputs come before the tap's channels.
        let skip = channels(device_of(uid)?, kAudioObjectPropertyScopeInput) as usize;
        // SAFETY: CATapDescription's documented initializer and properties.
        let (tap, tap_uid) = unsafe {
            let none = NSArray::<AnyObject>::new();
            let device = NSString::from_str(uid);
            let description: *mut AnyObject = msg_send![class, alloc];
            let description: *mut AnyObject =
                msg_send![description, initExcludingProcesses: &*none, andDeviceUID: &*device, withStream: 0isize];
            if description.is_null() {
                return Err(Error::Os { context: "Recording a playback device", message: "no tap description".into() });
            }
            let description = Retained::from_raw(description).unwrap();
            let _: () = msg_send![&*description, setPrivate: true];
            let mut tap = 0;
            check(create(Retained::as_ptr(&description).cast_mut(), &mut tap), "Tapping the playback device")?;
            let mut value: CFTypeRef = std::ptr::null();
            property(tap, kAudioTapPropertyUID, kAudioObjectPropertyScopeGlobal, &[], (&raw mut value).cast(), size_of::<CFTypeRef>() as u32);
            let tap_uid = Cf::owned(value);
            (tap, tap_uid)
        };
        let Some(tap_uid) = tap_uid else {
            // SAFETY: The tap made above.
            unsafe { destroy(tap) };
            return Err(Error::Os { context: "Tapping the playback device", message: "no tap id".into() });
        };
        let aggregate_uid = Cf::string(&CString::new(format!("telecine-tap-{}-{}", std::process::id(), now_hns())).unwrap());
        // The device itself runs the aggregate's clock; the tap follows it.
        let device_uid = Cf::string(&CString::new(uid).unwrap());
        let (uid_key, drift_key) = (Cf::string(c"uid"), Cf::string(c"drift"));
        let tap_entry = Cf::dictionary(&[(uid_key.0, tap_uid.0), (drift_key.0, ffi::boolean(true))]);
        let taps = Cf::array(&[tap_entry.0]);
        let sub_entry = Cf::dictionary(&[(uid_key.0, device_uid.0)]);
        let subs = Cf::array(&[sub_entry.0]);
        let (name_key, main_key, subs_key, private_key, taps_key, start_key) = (
            Cf::string(c"name"),
            Cf::string(c"master"),
            Cf::string(c"subdevices"),
            Cf::string(c"private"),
            Cf::string(c"taps"),
            Cf::string(c"tapautostart"),
        );
        let name = Cf::string(c"telecine tap");
        let description = Cf::dictionary(&[
            (uid_key.0, aggregate_uid.0),
            (name_key.0, name.0),
            (main_key.0, device_uid.0),
            (subs_key.0, subs.0),
            (private_key.0, ffi::boolean(true)),
            (taps_key.0, taps.0),
            (start_key.0, ffi::boolean(true)),
        ]);
        let mut aggregate = 0;
        // SAFETY: A complete aggregate description.
        let made = check(unsafe { AudioHardwareCreateAggregateDevice(description.0, &mut aggregate) }, "Tapping the playback device");
        let mut this = Self { input: None, aggregate: if made.is_ok() { aggregate } else { 0 }, tap, destroy };
        made?;
        this.input = Some(Input::open(aggregate, skip, rate, tx)?);
        Ok(this)
    }
}

impl Drop for Tap {
    fn drop(&mut self) {
        self.input = None;
        // SAFETY: Made in `open`, destroyed once.
        unsafe {
            if self.aggregate != 0 {
                AudioHardwareDestroyAggregateDevice(self.aggregate);
            }
            (self.destroy)(self.tap);
        }
    }
}
