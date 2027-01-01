//! The C parts of CoreFoundation, CoreMedia, CoreVideo, VideoToolbox and
//! AudioToolbox the recorder and the decoder call, with CF objects as plain
//! pointers.

#![allow(non_upper_case_globals, non_snake_case)]

use std::ffi::c_void;

use crate::clock::HNS_PER_SEC;
use crate::error::{Error, Result};

pub type CFTypeRef = *const c_void;
pub type OSStatus = i32;

/// A CoreFoundation callback table; only its address is used.
#[repr(C)]
pub struct Callbacks {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CmTime {
    pub value: i64,
    pub timescale: i32,
    pub flags: u32,
    pub epoch: i64,
}

const TIME_VALID: u32 = 1;

impl CmTime {
    pub const INVALID: Self = Self { value: 0, timescale: 0, flags: 0, epoch: 0 };

    pub fn from_hns(hns: i64) -> Self {
        Self { value: hns, timescale: HNS_PER_SEC as i32, flags: TIME_VALID, epoch: 0 }
    }

    pub fn hns(self) -> Option<i64> {
        (self.flags & TIME_VALID != 0 && self.timescale > 0)
            .then(|| (self.value as i128 * HNS_PER_SEC as i128 / self.timescale as i128) as i64)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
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
#[derive(Clone, Copy, Debug)]
pub struct AudioBuffer {
    pub mNumberChannels: u32,
    pub mDataByteSize: u32,
    pub mData: *mut c_void,
}

/// An `AudioBufferList` with room for `N` buffers.
#[repr(C)]
pub struct AudioBufferList<const N: usize> {
    pub mNumberBuffers: u32,
    pub mBuffers: [AudioBuffer; N],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct AudioStreamPacketDescription {
    pub mStartOffset: i64,
    pub mVariableFramesInPacket: u32,
    pub mDataByteSize: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct AudioConverterPrimeInfo {
    pub leadingFrames: u32,
    pub trailingFrames: u32,
}

pub type VTCompressionOutputCallback =
    unsafe extern "C" fn(refcon: *mut c_void, frame: *mut c_void, status: OSStatus, flags: u32, sample: CFTypeRef);

pub type VTDecompressionOutputCallback = unsafe extern "C" fn(
    refcon: *mut c_void,
    frame: *mut c_void,
    status: OSStatus,
    flags: u32,
    image: CFTypeRef,
    pts: CmTime,
    duration: CmTime,
);

#[repr(C)]
pub struct VTDecompressionOutputCallbackRecord {
    pub callback: Option<VTDecompressionOutputCallback>,
    pub refcon: *mut c_void,
}

pub type AudioConverterComplexInputDataProc = unsafe extern "C" fn(
    converter: *mut c_void,
    packets: *mut u32,
    data: *mut AudioBufferList<1>,
    descriptions: *mut *mut AudioStreamPacketDescription,
    user: *mut c_void,
) -> OSStatus;

pub const kCFNumberSInt32Type: isize = 3;
pub const kCFNumberSInt64Type: isize = 4;
pub const kCFNumberFloat64Type: isize = 6;
pub const kCFStringEncodingUTF8: u32 = 0x0800_0100;

pub const kCMVideoCodecType_H264: u32 = u32::from_be_bytes(*b"avc1");
pub const kCMVideoCodecType_HEVC: u32 = u32::from_be_bytes(*b"hvc1");
pub const kCMVideoCodecType_VP9: u32 = u32::from_be_bytes(*b"vp09");
pub const kCMVideoCodecType_AV1: u32 = u32::from_be_bytes(*b"av01");
pub const kCMVideoCodecType_MPEG2Video: u32 = u32::from_be_bytes(*b"mp2v");
pub const kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange: u32 = u32::from_be_bytes(*b"420v");
pub const kCVPixelFormatType_420YpCbCr8BiPlanarFullRange: u32 = u32::from_be_bytes(*b"420f");
pub const kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange: u32 = u32::from_be_bytes(*b"x420");
pub const kCVPixelFormatType_420YpCbCr10BiPlanarFullRange: u32 = u32::from_be_bytes(*b"xf20");
pub const kCVPixelBufferLock_ReadOnly: u64 = 1;
pub const kVTEncodeInfo_FrameDropped: u32 = 1 << 1;
pub const kVTDecodeInfo_FrameDropped: u32 = 1 << 1;
pub const kCMBlockBufferAssureMemoryNowFlag: u32 = 1;
pub const kVTInvalidSessionErr: OSStatus = -12903;
pub const kVTCouldNotFindVideoDecoderErr: OSStatus = -12906;
pub const kVTVideoDecoderUnsupportedDataFormatErr: OSStatus = -12910;
pub const kVTVideoDecoderMalfunctionErr: OSStatus = -12911;
pub const kVTVideoDecoderRemovedErr: OSStatus = -17690;
/// `RTLD_DEFAULT` of `<dlfcn.h>` on Darwin.
pub const RTLD_DEFAULT: *mut c_void = -2isize as *mut c_void;
pub const kCMSampleBufferFlag_AudioBufferList_Assure16ByteAlignment: u32 = 1;

pub const kAudioFormatLinearPCM: u32 = u32::from_be_bytes(*b"lpcm");
pub const kAudioFormatMPEG4AAC: u32 = u32::from_be_bytes(*b"aac ");
pub const kAudioFormatFlagIsFloat: u32 = 1;
pub const kAudioFormatFlagIsSignedInteger: u32 = 1 << 2;
pub const kAudioFormatFlagIsPacked: u32 = 1 << 3;
pub const kAudioFormatFlagIsNonInterleaved: u32 = 1 << 5;
pub const kAudioConverterEncodeBitRate: u32 = u32::from_be_bytes(*b"brat");
pub const kAudioConverterPrimeInfo: u32 = u32::from_be_bytes(*b"prim");
pub const kAudioConverterPropertyMaximumOutputPacketSize: u32 = u32::from_be_bytes(*b"xops");
pub const kAudioConverterCodecQuality: u32 = u32::from_be_bytes(*b"cdqu");
pub const kAudioConverterQuality_High: u32 = 0x60;

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    pub static kCFBooleanTrue: CFTypeRef;
    pub static kCFBooleanFalse: CFTypeRef;
    pub static kCFTypeDictionaryKeyCallBacks: Callbacks;
    pub static kCFTypeDictionaryValueCallBacks: Callbacks;
    pub static kCFTypeArrayCallBacks: Callbacks;
    pub fn CFRetain(cf: CFTypeRef) -> CFTypeRef;
    pub fn CFRelease(cf: CFTypeRef);
    pub fn CFNumberCreate(allocator: CFTypeRef, kind: isize, value: *const c_void) -> CFTypeRef;
    pub fn CFDataCreate(allocator: CFTypeRef, bytes: *const u8, length: isize) -> CFTypeRef;
    pub fn CFNumberGetValue(number: CFTypeRef, kind: isize, value: *mut c_void) -> u8;
    pub fn CFBooleanGetValue(boolean: CFTypeRef) -> u8;
    pub fn CFStringCreateWithCString(allocator: CFTypeRef, text: *const std::ffi::c_char, encoding: u32) -> CFTypeRef;
    pub fn CFDictionaryCreate(
        allocator: CFTypeRef,
        keys: *const CFTypeRef,
        values: *const CFTypeRef,
        count: isize,
        key_callbacks: *const Callbacks,
        value_callbacks: *const Callbacks,
    ) -> CFTypeRef;
    pub fn CFDictionaryGetValue(dictionary: CFTypeRef, key: CFTypeRef) -> CFTypeRef;
    pub fn CFArrayCreate(allocator: CFTypeRef, values: *const CFTypeRef, count: isize, callbacks: *const Callbacks)
    -> CFTypeRef;
    pub fn CFArrayGetCount(array: CFTypeRef) -> isize;
    pub fn CFArrayGetValueAtIndex(array: CFTypeRef, index: isize) -> CFTypeRef;
}

#[link(name = "CoreMedia", kind = "framework")]
unsafe extern "C" {
    pub static kCMSampleAttachmentKey_NotSync: CFTypeRef;
    pub static kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms: CFTypeRef;
    pub static kCMFormatDescriptionExtension_MasteringDisplayColorVolume: CFTypeRef;
    pub static kCMFormatDescriptionExtension_ContentLightLevelInfo: CFTypeRef;
    pub fn CMVideoFormatDescriptionCreate(
        allocator: CFTypeRef,
        codec: u32,
        width: i32,
        height: i32,
        extensions: CFTypeRef,
        description: *mut CFTypeRef,
    ) -> OSStatus;
    pub fn CMVideoFormatDescriptionCreateFromH264ParameterSets(
        allocator: CFTypeRef,
        count: usize,
        sets: *const *const u8,
        sizes: *const usize,
        length_size: i32,
        description: *mut CFTypeRef,
    ) -> OSStatus;
    pub fn CMVideoFormatDescriptionCreateFromHEVCParameterSets(
        allocator: CFTypeRef,
        count: usize,
        sets: *const *const u8,
        sizes: *const usize,
        length_size: i32,
        extensions: CFTypeRef,
        description: *mut CFTypeRef,
    ) -> OSStatus;
    pub fn CMBlockBufferCreateWithMemoryBlock(
        structure_allocator: CFTypeRef,
        memory: *mut c_void,
        block_length: usize,
        block_allocator: CFTypeRef,
        custom_source: *const c_void,
        offset: usize,
        length: usize,
        flags: u32,
        block: *mut CFTypeRef,
    ) -> OSStatus;
    pub fn CMBlockBufferReplaceDataBytes(source: *const c_void, block: CFTypeRef, offset: usize, length: usize) -> OSStatus;
    pub fn CMSampleBufferCreate(
        allocator: CFTypeRef,
        data: CFTypeRef,
        data_ready: u8,
        make_ready: *const c_void,
        make_ready_refcon: *mut c_void,
        description: CFTypeRef,
        samples: isize,
        timing_count: isize,
        timing: *const c_void,
        size_count: isize,
        sizes: *const usize,
        sample: *mut CFTypeRef,
    ) -> OSStatus;
    pub fn CMSampleBufferGetSampleAttachmentsArray(sample: CFTypeRef, create: u8) -> CFTypeRef;
    pub fn CMSampleBufferGetDataBuffer(sample: CFTypeRef) -> CFTypeRef;
    pub fn CMSampleBufferGetImageBuffer(sample: CFTypeRef) -> CFTypeRef;
    pub fn CMSampleBufferGetFormatDescription(sample: CFTypeRef) -> CFTypeRef;
    pub fn CMSampleBufferGetPresentationTimeStamp(sample: CFTypeRef) -> CmTime;
    pub fn CMSampleBufferGetNumSamples(sample: CFTypeRef) -> isize;
    pub fn CMSampleBufferDataIsReady(sample: CFTypeRef) -> u8;
    pub fn CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(
        sample: CFTypeRef,
        size_needed: *mut usize,
        list: *mut c_void,
        list_size: usize,
        structure_allocator: CFTypeRef,
        block_allocator: CFTypeRef,
        flags: u32,
        block: *mut CFTypeRef,
    ) -> OSStatus;
    pub fn CMBlockBufferGetDataLength(block: CFTypeRef) -> usize;
    pub fn CMBlockBufferCopyDataBytes(block: CFTypeRef, offset: usize, length: usize, destination: *mut c_void)
    -> OSStatus;
    pub fn CMAudioFormatDescriptionGetStreamBasicDescription(
        description: CFTypeRef,
    ) -> *const AudioStreamBasicDescription;
    pub fn CMVideoFormatDescriptionGetH264ParameterSetAtIndex(
        description: CFTypeRef,
        index: usize,
        set: *mut *const u8,
        size: *mut usize,
        count: *mut usize,
        length_size: *mut i32,
    ) -> OSStatus;
    pub fn CMVideoFormatDescriptionGetHEVCParameterSetAtIndex(
        description: CFTypeRef,
        index: usize,
        set: *mut *const u8,
        size: *mut usize,
        count: *mut usize,
        length_size: *mut i32,
    ) -> OSStatus;
    pub fn CMClockGetHostTimeClock() -> CFTypeRef;
    pub fn CMClockGetTime(clock: CFTypeRef) -> CmTime;
}

#[link(name = "VideoToolbox", kind = "framework")]
unsafe extern "C" {
    pub static kVTCompressionPropertyKey_RealTime: CFTypeRef;
    pub static kVTCompressionPropertyKey_ProfileLevel: CFTypeRef;
    pub static kVTCompressionPropertyKey_AverageBitRate: CFTypeRef;
    pub static kVTCompressionPropertyKey_DataRateLimits: CFTypeRef;
    pub static kVTCompressionPropertyKey_Quality: CFTypeRef;
    pub static kVTCompressionPropertyKey_MaxKeyFrameIntervalDuration: CFTypeRef;
    pub static kVTCompressionPropertyKey_MaxKeyFrameInterval: CFTypeRef;
    pub static kVTCompressionPropertyKey_AllowFrameReordering: CFTypeRef;
    pub static kVTCompressionPropertyKey_ExpectedFrameRate: CFTypeRef;
    pub static kVTCompressionPropertyKey_ColorPrimaries: CFTypeRef;
    pub static kVTCompressionPropertyKey_TransferFunction: CFTypeRef;
    pub static kVTCompressionPropertyKey_YCbCrMatrix: CFTypeRef;
    pub static kVTProfileLevel_H264_High_AutoLevel: CFTypeRef;
    pub static kVTProfileLevel_HEVC_Main_AutoLevel: CFTypeRef;
    pub static kVTVideoEncoderSpecification_EnableHardwareAcceleratedVideoEncoder: CFTypeRef;
    pub static kVTEncodeFrameOptionKey_ForceKeyFrame: CFTypeRef;
    pub static kVTProfileLevel_HEVC_Main10_AutoLevel: CFTypeRef;
    pub static kVTDecompressionPropertyKey_RealTime: CFTypeRef;
    pub static kVTVideoDecoderSpecification_EnableHardwareAcceleratedVideoDecoder: CFTypeRef;
    pub fn VTCompressionSessionCreate(
        allocator: CFTypeRef,
        width: i32,
        height: i32,
        codec: u32,
        specification: CFTypeRef,
        source_attributes: CFTypeRef,
        data_allocator: CFTypeRef,
        callback: Option<VTCompressionOutputCallback>,
        refcon: *mut c_void,
        session: *mut CFTypeRef,
    ) -> OSStatus;
    pub fn VTCompressionSessionPrepareToEncodeFrames(session: CFTypeRef) -> OSStatus;
    pub fn VTCompressionSessionEncodeFrame(
        session: CFTypeRef,
        image: CFTypeRef,
        pts: CmTime,
        duration: CmTime,
        properties: CFTypeRef,
        frame_refcon: *mut c_void,
        flags: *mut u32,
    ) -> OSStatus;
    pub fn VTCompressionSessionCompleteFrames(session: CFTypeRef, until: CmTime) -> OSStatus;
    pub fn VTCompressionSessionInvalidate(session: CFTypeRef);
    pub fn VTCompressionSessionGetPixelBufferPool(session: CFTypeRef) -> CFTypeRef;
    pub fn VTSessionSetProperty(session: CFTypeRef, key: CFTypeRef, value: CFTypeRef) -> OSStatus;
    pub fn VTDecompressionSessionCreate(
        allocator: CFTypeRef,
        description: CFTypeRef,
        specification: CFTypeRef,
        image_attributes: CFTypeRef,
        callback: *const VTDecompressionOutputCallbackRecord,
        session: *mut CFTypeRef,
    ) -> OSStatus;
    pub fn VTDecompressionSessionDecodeFrame(
        session: CFTypeRef,
        sample: CFTypeRef,
        flags: u32,
        frame_refcon: *mut c_void,
        info: *mut u32,
    ) -> OSStatus;
    pub fn VTDecompressionSessionCanAcceptFormatDescription(session: CFTypeRef, description: CFTypeRef) -> u8;
    pub fn VTDecompressionSessionInvalidate(session: CFTypeRef);
    pub fn VTIsHardwareDecodeSupported(codec: u32) -> u8;
}

#[link(name = "CoreVideo", kind = "framework")]
unsafe extern "C" {
    pub static kCVPixelBufferPixelFormatTypeKey: CFTypeRef;
    pub static kCVPixelBufferIOSurfacePropertiesKey: CFTypeRef;
    pub static kCVPixelBufferMetalCompatibilityKey: CFTypeRef;
    pub static kCVPixelBufferWidthKey: CFTypeRef;
    pub static kCVPixelBufferHeightKey: CFTypeRef;
    pub static kCVImageBufferColorPrimaries_ITU_R_709_2: CFTypeRef;
    pub static kCVImageBufferTransferFunction_ITU_R_709_2: CFTypeRef;
    pub static kCVImageBufferYCbCrMatrix_ITU_R_709_2: CFTypeRef;
    pub fn CVPixelBufferPoolCreatePixelBuffer(allocator: CFTypeRef, pool: CFTypeRef, buffer: *mut CFTypeRef) -> i32;
    pub fn CVPixelBufferCreate(
        allocator: CFTypeRef,
        width: usize,
        height: usize,
        format: u32,
        attributes: CFTypeRef,
        buffer: *mut CFTypeRef,
    ) -> i32;
    pub fn CVPixelBufferLockBaseAddress(buffer: CFTypeRef, flags: u64) -> i32;
    pub fn CVPixelBufferUnlockBaseAddress(buffer: CFTypeRef, flags: u64) -> i32;
    pub fn CVPixelBufferGetWidth(buffer: CFTypeRef) -> usize;
    pub fn CVPixelBufferGetHeight(buffer: CFTypeRef) -> usize;
    pub fn CVPixelBufferGetPixelFormatType(buffer: CFTypeRef) -> u32;
    pub fn CVPixelBufferGetPlaneCount(buffer: CFTypeRef) -> usize;
    pub fn CVPixelBufferGetBaseAddressOfPlane(buffer: CFTypeRef, plane: usize) -> *mut c_void;
    pub fn CVPixelBufferGetBytesPerRowOfPlane(buffer: CFTypeRef, plane: usize) -> usize;
    pub fn CVPixelBufferGetHeightOfPlane(buffer: CFTypeRef, plane: usize) -> usize;
}

// In libSystem, which every program links.
unsafe extern "C" {
    pub fn dlsym(handle: *mut c_void, symbol: *const std::ffi::c_char) -> *mut c_void;
}

#[link(name = "AudioToolbox", kind = "framework")]
unsafe extern "C" {
    pub fn AudioConverterNew(
        from: *const AudioStreamBasicDescription,
        to: *const AudioStreamBasicDescription,
        converter: *mut *mut c_void,
    ) -> OSStatus;
    pub fn AudioConverterDispose(converter: *mut c_void) -> OSStatus;
    pub fn AudioConverterSetProperty(converter: *mut c_void, id: u32, size: u32, data: *const c_void) -> OSStatus;
    pub fn AudioConverterGetProperty(converter: *mut c_void, id: u32, size: *mut u32, data: *mut c_void) -> OSStatus;
    pub fn AudioConverterFillComplexBuffer(
        converter: *mut c_void,
        input: AudioConverterComplexInputDataProc,
        user: *mut c_void,
        packets: *mut u32,
        output: *mut AudioBufferList<1>,
        descriptions: *mut AudioStreamPacketDescription,
    ) -> OSStatus;
}

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    pub fn CGMainDisplayID() -> u32;
    pub fn CGPreflightScreenCaptureAccess() -> bool;
    pub fn CGRequestScreenCaptureAccess() -> bool;
    pub fn CGWindowListCopyWindowInfo(option: u32, relative_to: u32) -> CFTypeRef;
    pub fn CGRectMakeWithDictionaryRepresentation(dictionary: CFTypeRef, rect: *mut objc2_core_foundation::CGRect) -> bool;
    pub static kCGWindowBounds: CFTypeRef;
}

/// `kCGWindowListOptionIncludingWindow`.
pub const WINDOW_LIST_INCLUDING: u32 = 1 << 3;

/// An owned CoreFoundation object, released on drop.
pub struct Cf(pub CFTypeRef);

// SAFETY: CoreFoundation's retain and release are thread safe, and the
// objects held here aren't changed after they are made.
unsafe impl Send for Cf {}
unsafe impl Sync for Cf {}

impl Cf {
    /// Takes ownership of an object from a Create or Copy call.
    pub fn owned(object: CFTypeRef) -> Option<Self> {
        (!object.is_null()).then_some(Self(object))
    }

    /// Retains an object the caller doesn't own.
    pub fn retained(object: CFTypeRef) -> Option<Self> {
        // SAFETY: A live object from the system.
        (!object.is_null()).then(|| Self(unsafe { CFRetain(object) }))
    }

    pub fn i32(value: i32) -> Self {
        // SAFETY: The value outlives the call, which copies it.
        Self(unsafe { CFNumberCreate(std::ptr::null(), kCFNumberSInt32Type, (&raw const value).cast()) })
    }

    pub fn f64(value: f64) -> Self {
        // SAFETY: As above.
        Self(unsafe { CFNumberCreate(std::ptr::null(), kCFNumberFloat64Type, (&raw const value).cast()) })
    }

    pub fn dictionary(pairs: &[(CFTypeRef, CFTypeRef)]) -> Self {
        let keys: Vec<CFTypeRef> = pairs.iter().map(|p| p.0).collect();
        let values: Vec<CFTypeRef> = pairs.iter().map(|p| p.1).collect();
        // SAFETY: The arrays hold live CF objects, which the dictionary retains.
        Self(unsafe {
            CFDictionaryCreate(
                std::ptr::null(),
                keys.as_ptr(),
                values.as_ptr(),
                pairs.len() as isize,
                &raw const kCFTypeDictionaryKeyCallBacks,
                &raw const kCFTypeDictionaryValueCallBacks,
            )
        })
    }

    /// A string, for keys newer systems define: linking their symbols would
    /// keep the library from loading on older ones.
    pub fn string(text: &std::ffi::CStr) -> Self {
        // SAFETY: A valid C string, copied by the call.
        Self(unsafe { CFStringCreateWithCString(std::ptr::null(), text.as_ptr(), kCFStringEncodingUTF8) })
    }

    pub fn data(bytes: &[u8]) -> Self {
        // SAFETY: The bytes are copied by the call.
        Self(unsafe { CFDataCreate(std::ptr::null(), bytes.as_ptr(), bytes.len() as isize) })
    }

    pub fn array(items: &[CFTypeRef]) -> Self {
        // SAFETY: As above.
        Self(unsafe {
            CFArrayCreate(std::ptr::null(), items.as_ptr(), items.len() as isize, &raw const kCFTypeArrayCallBacks)
        })
    }
}

impl Clone for Cf {
    fn clone(&self) -> Self {
        // SAFETY: A live object.
        Self(unsafe { CFRetain(self.0) })
    }
}

impl Drop for Cf {
    fn drop(&mut self) {
        // SAFETY: Owned since `owned`, `retained` or `clone`.
        unsafe { CFRelease(self.0) }
    }
}

pub fn boolean(on: bool) -> CFTypeRef {
    // SAFETY: Constants of CoreFoundation.
    unsafe { if on { kCFBooleanTrue } else { kCFBooleanFalse } }
}

/// An error unless `status` is zero.
pub fn check(status: OSStatus, context: &'static str) -> Result<()> {
    if status == 0 {
        return Ok(());
    }
    // Most statuses are four letters.
    let code = status.to_be_bytes();
    let message = if code.iter().all(|b| b.is_ascii_graphic() || *b == b' ') {
        format!("'{}' ({status})", String::from_utf8_lossy(&code))
    } else {
        format!("status {status}")
    };
    Err(Error::Os { context, message })
}

/// The host clock, which CoreMedia stamps captured samples with, in 100 ns.
pub fn host_now() -> i64 {
    // SAFETY: The host clock is a shared singleton.
    unsafe { CMClockGetTime(CMClockGetHostTimeClock()) }.hns().unwrap_or(0)
}

/// The value a sample buffer's first attachment dictionary holds for `key`.
///
/// # Safety
///
/// `sample` must be a live `CMSampleBuffer`.
pub unsafe fn attachment(sample: CFTypeRef, key: CFTypeRef) -> CFTypeRef {
    unsafe {
        let array = CMSampleBufferGetSampleAttachmentsArray(sample, 0);
        if array.is_null() || CFArrayGetCount(array) == 0 {
            return std::ptr::null();
        }
        CFDictionaryGetValue(CFArrayGetValueAtIndex(array, 0), key)
    }
}
