//! The C parts of CoreGraphics, CoreFoundation, CoreText, AudioToolbox and CoreAudio
//! the player calls, and the frameworks whose classes it sends messages to.

#![allow(non_snake_case, non_upper_case_globals)]

use std::ffi::c_void;

use objc2::encode::{Encoding, RefEncode};
use objc2_core_foundation::CGFloat;

/// `CGColorRef`'s target, with the encoding Objective-C methods give it.
#[repr(C)]
pub struct CGColor {
    _private: [u8; 0],
}

// SAFETY: Methods taking a CGColorRef are encoded `^{CGColor=}`.
unsafe impl RefEncode for CGColor {
    const ENCODING_REF: Encoding = Encoding::Pointer(&Encoding::Struct("CGColor", &[]));
}

pub type CGImageRef = *mut c_void;
pub type OSStatus = i32;

/// BGRA in memory: 32-bit little-endian words with the unused byte first.
pub const kCGBitmapByteOrder32Little: u32 = 2 << 12;
pub const kCGImageAlphaNoneSkipFirst: u32 = 6;
pub const kCGImageAlphaPremultipliedFirst: u32 = 2;

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    pub fn CFDataCreate(allocator: *const c_void, bytes: *const u8, length: isize) -> *const c_void;
    pub fn CFRelease(cf: *const c_void);
}

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    pub static kCGColorSpaceSRGB: *const c_void;
    pub fn CGColorSpaceCreateWithName(name: *const c_void) -> *mut c_void;
    pub fn CGColorSpaceRelease(space: *mut c_void);
    pub fn CGDataProviderCreateWithCFData(data: *const c_void) -> *mut c_void;
    pub fn CGDataProviderRelease(provider: *mut c_void);
    pub fn CGImageCreate(
        width: usize,
        height: usize,
        bits_per_component: usize,
        bits_per_pixel: usize,
        bytes_per_row: usize,
        space: *mut c_void,
        bitmap_info: u32,
        provider: *mut c_void,
        decode: *const CGFloat,
        should_interpolate: bool,
        intent: i32,
    ) -> CGImageRef;
    pub fn CGImageRelease(image: CGImageRef);
    pub fn CGColorCreateGenericRGB(red: CGFloat, green: CGFloat, blue: CGFloat, alpha: CGFloat) -> *mut CGColor;
    pub fn CGColorRelease(color: *mut CGColor);
}

#[repr(C)]
pub struct CTParagraphStyleSetting {
    pub spec: u32,
    pub value_size: usize,
    pub value: *const c_void,
}

pub const kCTParagraphStyleSpecifierAlignment: u32 = 0;
pub const kCTTextAlignmentCenter: u8 = 2;

#[link(name = "CoreText", kind = "framework")]
unsafe extern "C" {
    pub static kCTFontAttributeName: *const c_void;
    pub static kCTParagraphStyleAttributeName: *const c_void;
    pub static kCTStrokeWidthAttributeName: *const c_void;
    pub static kCTStrokeColorAttributeName: *const c_void;
    pub fn CTParagraphStyleCreate(settings: *const CTParagraphStyleSetting, count: usize) -> *const c_void;
}

// Classes only reached through the Objective-C runtime.
#[link(name = "AppKit", kind = "framework")]
unsafe extern "C" {}
#[link(name = "QuartzCore", kind = "framework")]
unsafe extern "C" {}

#[repr(C)]
pub struct AudioComponentDescription {
    pub componentType: u32,
    pub componentSubType: u32,
    pub componentManufacturer: u32,
    pub componentFlags: u32,
    pub componentFlagsMask: u32,
}

#[repr(C)]
#[derive(Default)]
pub struct AudioStreamBasicDescription {
    pub mSampleRate: f64,
    pub mFormatID: u32,
    pub mFormatFlags: u32,
    pub mBytesPerPacket: u32,
    pub mFramesPerPacket: u32,
    pub mBytesPerFrame: u32,
    pub mChannelsPerFrame: u32,
    pub mBitsPerChannel: u32,
    pub mReserved: u32,
}

#[repr(C)]
pub struct AudioBuffer {
    pub mNumberChannels: u32,
    pub mDataByteSize: u32,
    pub mData: *mut c_void,
}

#[repr(C)]
pub struct AudioBufferList {
    pub mNumberBuffers: u32,
    pub mBuffers: [AudioBuffer; 1],
}

pub type RenderCallback = unsafe extern "C" fn(
    refcon: *mut c_void,
    flags: *mut u32,
    timestamp: *const c_void,
    bus: u32,
    frames: u32,
    data: *mut AudioBufferList,
) -> OSStatus;

#[repr(C)]
pub struct AURenderCallbackStruct {
    pub inputProc: RenderCallback,
    pub inputProcRefCon: *mut c_void,
}

#[repr(C)]
pub struct AudioObjectPropertyAddress {
    pub mSelector: u32,
    pub mScope: u32,
    pub mElement: u32,
}

/// A four-character code.
pub const fn fourcc(code: &[u8; 4]) -> u32 {
    u32::from_be_bytes(*code)
}

pub const kAudioUnitType_Output: u32 = fourcc(b"auou");
pub const kAudioUnitSubType_DefaultOutput: u32 = fourcc(b"def ");
pub const kAudioUnitManufacturer_Apple: u32 = fourcc(b"appl");
pub const kAudioFormatLinearPCM: u32 = fourcc(b"lpcm");
pub const kAudioFormatFlagIsFloat: u32 = 1;
pub const kAudioFormatFlagIsPacked: u32 = 8;
pub const kAudioUnitProperty_StreamFormat: u32 = 8;
pub const kAudioUnitProperty_Latency: u32 = 12;
pub const kAudioUnitProperty_SetRenderCallback: u32 = 23;
pub const kAudioOutputUnitProperty_CurrentDevice: u32 = 2000;
pub const kAudioUnitScope_Global: u32 = 0;
pub const kAudioUnitScope_Input: u32 = 1;
pub const kAudioDevicePropertyLatency: u32 = fourcc(b"ltnc");
pub const kAudioDevicePropertySafetyOffset: u32 = fourcc(b"saft");
pub const kAudioDevicePropertyBufferFrameSize: u32 = fourcc(b"fsiz");
pub const kAudioDevicePropertyNominalSampleRate: u32 = fourcc(b"nsrt");
pub const kAudioObjectPropertyScopeOutput: u32 = fourcc(b"outp");
pub const kAudioObjectPropertyScopeGlobal: u32 = fourcc(b"glob");
pub const kAudioObjectPropertyElementMain: u32 = 0;

#[link(name = "AudioToolbox", kind = "framework")]
unsafe extern "C" {
    pub fn AudioComponentFindNext(component: *mut c_void, description: *const AudioComponentDescription) -> *mut c_void;
    pub fn AudioComponentInstanceNew(component: *mut c_void, instance: *mut *mut c_void) -> OSStatus;
    pub fn AudioComponentInstanceDispose(instance: *mut c_void) -> OSStatus;
    pub fn AudioUnitInitialize(unit: *mut c_void) -> OSStatus;
    pub fn AudioUnitUninitialize(unit: *mut c_void) -> OSStatus;
    pub fn AudioUnitSetProperty(unit: *mut c_void, id: u32, scope: u32, element: u32, data: *const c_void, size: u32) -> OSStatus;
    pub fn AudioUnitGetProperty(unit: *mut c_void, id: u32, scope: u32, element: u32, data: *mut c_void, size: *mut u32) -> OSStatus;
    pub fn AudioOutputUnitStart(unit: *mut c_void) -> OSStatus;
    pub fn AudioOutputUnitStop(unit: *mut c_void) -> OSStatus;
}

#[link(name = "CoreAudio", kind = "framework")]
unsafe extern "C" {
    pub fn AudioObjectGetPropertyData(
        object: u32,
        address: *const AudioObjectPropertyAddress,
        qualifier_size: u32,
        qualifier: *const c_void,
        size: *mut u32,
        data: *mut c_void,
    ) -> OSStatus;
}
