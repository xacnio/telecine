//! The default output through its AudioUnit: the unit's render callback
//! takes samples from a queue the sound's thread fills.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::Mutex;

use super::super::audio::RATE;
use super::super::SoundOut;
use super::ffi::*;
use crate::{Result, HNS};

/// 100 ms of frames queued at most.
const SIZE: u32 = (RATE / 10) as u32;

pub struct Unit {
    unit: *mut c_void,
    /// Shared with the render callback, which holds it as a raw pointer.
    queue: *const Mutex<VecDeque<f32>>,
    latency: i64,
    running: bool,
}

// SAFETY: The unit and the queue's pointer are used by one thread at a time;
// the callback only reaches the queue through its lock.
unsafe impl Send for Unit {}

/// Fills the device's buffer from the queue, silence where it runs out.
unsafe extern "C" fn render(
    refcon: *mut c_void,
    _flags: *mut u32,
    _timestamp: *const c_void,
    _bus: u32,
    frames: u32,
    data: *mut AudioBufferList,
) -> OSStatus {
    // SAFETY: The queue outlives the unit, and the unit gives one interleaved
    // buffer of `frames` stereo f32 frames.
    unsafe {
        let queue = &*(refcon as *const Mutex<VecDeque<f32>>);
        let buffer = &mut (*data).mBuffers[0];
        let length = (frames as usize * 2).min(buffer.mDataByteSize as usize / 4);
        let out = std::slice::from_raw_parts_mut(buffer.mData.cast::<f32>(), length);
        let filled = match queue.try_lock() {
            Ok(mut queue) => {
                let n = queue.len().min(out.len());
                for (o, s) in out.iter_mut().zip(queue.drain(..n)) {
                    *o = s;
                }
                n
            }
            Err(_) => 0,
        };
        out[filled..].fill(0.0);
    }
    0
}

fn check(status: OSStatus, what: &str) -> Result<()> {
    if status == 0 { Ok(()) } else { Err(format!("{what}: OSStatus {status}").into()) }
}

impl Unit {
    /// How long after the callback takes a sample it is heard: the device's
    /// buffer, latency and safety offset, and the unit's own.
    ///
    /// # Safety
    /// `unit` is an initialized output unit.
    unsafe fn measure(unit: *mut c_void) -> i64 {
        // SAFETY: Property reads into values of the sizes given.
        unsafe {
            let mut unit_latency = 0f64;
            let mut size = size_of::<f64>() as u32;
            AudioUnitGetProperty(unit, kAudioUnitProperty_Latency, kAudioUnitScope_Global, 0, (&raw mut unit_latency).cast(), &mut size);
            let mut device = 0u32;
            let mut size = size_of::<u32>() as u32;
            let status = AudioUnitGetProperty(
                unit,
                kAudioOutputUnitProperty_CurrentDevice,
                kAudioUnitScope_Global,
                0,
                (&raw mut device).cast(),
                &mut size,
            );
            let read = |selector: u32, scope: u32, out: *mut c_void, size: u32| {
                let address = AudioObjectPropertyAddress { mSelector: selector, mScope: scope, mElement: kAudioObjectPropertyElementMain };
                let mut size = size;
                AudioObjectGetPropertyData(device, &address, 0, std::ptr::null(), &mut size, out) == 0
            };
            let (mut latency, mut safety, mut buffer, mut rate) = (0u32, 0u32, 512u32, RATE as f64);
            if status == 0 {
                let output = kAudioObjectPropertyScopeOutput;
                read(kAudioDevicePropertyLatency, output, (&raw mut latency).cast(), 4);
                read(kAudioDevicePropertySafetyOffset, output, (&raw mut safety).cast(), 4);
                read(kAudioDevicePropertyBufferFrameSize, kAudioObjectPropertyScopeGlobal, (&raw mut buffer).cast(), 4);
                read(kAudioDevicePropertyNominalSampleRate, kAudioObjectPropertyScopeGlobal, (&raw mut rate).cast(), 8);
            }
            let frames = (latency + safety + buffer) as f64 / rate.max(1.0);
            ((frames + unit_latency) * HNS as f64) as i64
        }
    }

    fn queue(&self) -> &Mutex<VecDeque<f32>> {
        // SAFETY: Made in `open`, freed in `drop`.
        unsafe { &*self.queue }
    }
}

impl SoundOut for Unit {
    fn open() -> Result<Self> {
        let description = AudioComponentDescription {
            componentType: kAudioUnitType_Output,
            componentSubType: kAudioUnitSubType_DefaultOutput,
            componentManufacturer: kAudioUnitManufacturer_Apple,
            componentFlags: 0,
            componentFlagsMask: 0,
        };
        let format = AudioStreamBasicDescription {
            mSampleRate: RATE as f64,
            mFormatID: kAudioFormatLinearPCM,
            mFormatFlags: kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked,
            mBytesPerPacket: 8,
            mFramesPerPacket: 1,
            mBytesPerFrame: 8,
            mChannelsPerFrame: 2,
            mBitsPerChannel: 32,
            mReserved: 0,
        };
        let queue = Box::into_raw(Box::new(Mutex::new(VecDeque::<f32>::new())));
        // SAFETY: AudioToolbox calls with values of the sizes given; the
        // queue lives until the unit is disposed.
        unsafe {
            let component = AudioComponentFindNext(std::ptr::null_mut(), &description);
            let mut unit = std::ptr::null_mut();
            if component.is_null() || AudioComponentInstanceNew(component, &mut unit) != 0 || unit.is_null() {
                drop(Box::from_raw(queue));
                return Err("no default sound output".into());
            }
            let mut this = Self { unit, queue, latency: 0, running: false };
            let callback = AURenderCallbackStruct { inputProc: render, inputProcRefCon: queue as *mut c_void };
            check(
                AudioUnitSetProperty(
                    unit,
                    kAudioUnitProperty_StreamFormat,
                    kAudioUnitScope_Input,
                    0,
                    (&raw const format).cast(),
                    size_of::<AudioStreamBasicDescription>() as u32,
                ),
                "setting the output's format",
            )?;
            check(
                AudioUnitSetProperty(
                    unit,
                    kAudioUnitProperty_SetRenderCallback,
                    kAudioUnitScope_Input,
                    0,
                    (&raw const callback).cast(),
                    size_of::<AURenderCallbackStruct>() as u32,
                ),
                "setting the output's callback",
            )?;
            check(AudioUnitInitialize(unit), "starting the output")?;
            this.latency = Self::measure(unit);
            Ok(this)
        }
    }

    fn size(&self) -> u32 {
        SIZE
    }

    fn queued(&self) -> Result<u32> {
        Ok((self.queue().lock().unwrap().len() / 2) as u32)
    }

    fn latency(&self) -> i64 {
        self.latency
    }

    fn running(&self) -> bool {
        self.running
    }

    fn start(&mut self) -> Result<()> {
        if !self.running {
            // SAFETY: An initialized unit.
            check(unsafe { AudioOutputUnitStart(self.unit) }, "starting the sound")?;
            self.running = true;
        }
        Ok(())
    }

    fn stop(&mut self) -> Result<()> {
        if self.running {
            // SAFETY: A started unit.
            check(unsafe { AudioOutputUnitStop(self.unit) }, "stopping the sound")?;
            self.running = false;
        }
        Ok(())
    }

    fn reset(&mut self) -> Result<()> {
        self.stop()?;
        self.queue().lock().unwrap().clear();
        Ok(())
    }

    fn write(&mut self, samples: impl Iterator<Item = f32>, _frames: u32, gain: f32) -> Result<()> {
        self.queue().lock().unwrap().extend(samples.map(|s| s * gain));
        Ok(())
    }
}

impl Drop for Unit {
    fn drop(&mut self) {
        // SAFETY: The unit stops calling back once disposed; the queue goes
        // after it.
        unsafe {
            AudioOutputUnitStop(self.unit);
            AudioUnitUninitialize(self.unit);
            AudioComponentInstanceDispose(self.unit);
            drop(Box::from_raw(self.queue.cast_mut()));
        }
    }
}
