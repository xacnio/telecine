//! Screen, window and audio capture with ScreenCaptureKit.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use block2::RcBlock;
use dispatch2::{DispatchQoS, DispatchQueue, DispatchQueueAttr, DispatchRetained};
use objc2::rc::Retained;
use objc2::runtime::{AnyClass, NSObject, NSObjectProtocol, ProtocolObject};
use objc2::{define_class, msg_send, sel, AllocAnyThread, ClassType, DefinedClass};
use objc2_core_foundation::{CGPoint, CGRect, CGSize};
use objc2_core_media::{CMSampleBuffer, CMTime, CMTimeFlags};
use objc2_foundation::{NSArray, NSError, NSString};
use objc2_screen_capture_kit::{
    SCContentFilter, SCRunningApplication, SCShareableContent, SCStream, SCStreamConfiguration, SCStreamDelegate,
    SCStreamFrameInfoStatus, SCStreamOutput, SCStreamOutputType, SCWindow,
};

use super::ffi::{self, Cf, CFTypeRef};
use crate::clock::now_hns;
use crate::error::{Error, Result};
use crate::session::AudioChunk;

/// What to record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// The main display.
    PrimaryMonitor,
    /// A display by its `CGDirectDisplayID`.
    Monitor(u32),
    /// A window by its `CGWindowID`.
    Window(u32),
}

/// What the capture callbacks share with the recorder.
pub(crate) struct Shared {
    /// The newest complete frame and a number that changes with it.
    pub latest: Mutex<Option<(Cf, u64)>>,
    pub arrived: AtomicU64,
    pub system: Mutex<Option<Sender<AudioChunk>>>,
    pub microphone: Mutex<Option<Sender<AudioChunk>>>,
    /// Why the capture stopped on its own.
    pub failed: Mutex<Option<String>>,
    /// The recording clock minus the host clock.
    offset: i64,
}

impl Shared {
    pub fn new() -> Self {
        Self {
            latest: Mutex::new(None),
            arrived: AtomicU64::new(0),
            system: Mutex::new(None),
            microphone: Mutex::new(None),
            failed: Mutex::new(None),
            offset: now_hns() - ffi::host_now(),
        }
    }

    fn arrive(&self, sample: &CMSampleBuffer, kind: SCStreamOutputType) {
        let sample: CFTypeRef = (sample as *const CMSampleBuffer).cast();
        // SAFETY: The buffer is live for the length of the callback.
        unsafe {
            if ffi::CMSampleBufferDataIsReady(sample) == 0 {
                return;
            }
            if kind == SCStreamOutputType::Screen {
                self.frame(sample);
            } else {
                self.sound(sample, kind);
            }
        }
    }

    unsafe fn frame(&self, sample: CFTypeRef) {
        unsafe {
            // Only complete frames carry a picture; idle ones repeat the last.
            let key: CFTypeRef = (SCStreamFrameInfoStatus as *const NSString).cast();
            let status = ffi::attachment(sample, key);
            let mut value = -1i64;
            if status.is_null() || ffi::CFNumberGetValue(status, ffi::kCFNumberSInt64Type, (&raw mut value).cast()) == 0 {
                return;
            }
            if value != 0 {
                return;
            }
            let Some(image) = Cf::retained(ffi::CMSampleBufferGetImageBuffer(sample)) else { return };
            let mut latest = self.latest.lock().unwrap();
            let generation = latest.as_ref().map_or(1, |l| l.1 + 1);
            *latest = Some((image, generation));
            self.arrived.fetch_add(1, Ordering::Relaxed);
        }
    }

    unsafe fn sound(&self, sample: CFTypeRef, kind: SCStreamOutputType) {
        unsafe {
            let Some(at) = ffi::CMSampleBufferGetPresentationTimeStamp(sample).hns() else { return };
            let Some(pcm) = interleave(sample) else { return };
            let sender = if kind == SCStreamOutputType::Microphone { &self.microphone } else { &self.system };
            if let Some(tx) = sender.lock().unwrap().as_ref() {
                let _ = tx.send(AudioChunk { at: at + self.offset, pcm });
            }
        }
    }
}

/// The sample buffer's audio as interleaved stereo `f32`.
unsafe fn interleave(sample: CFTypeRef) -> Option<Vec<f32>> {
    unsafe {
        let description = ffi::CMSampleBufferGetFormatDescription(sample);
        if description.is_null() {
            return None;
        }
        let format = ffi::CMAudioFormatDescriptionGetStreamBasicDescription(description).as_ref().copied()?;
        let frames = ffi::CMSampleBufferGetNumSamples(sample).max(0) as usize;
        // Newer systems refuse a list larger than the one they ask for.
        let mut size = 0usize;
        let status = ffi::CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(
            sample,
            &mut size,
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            std::ptr::null(),
            ffi::kCMSampleBufferFlag_AudioBufferList_Assure16ByteAlignment,
            std::ptr::null_mut(),
        );
        if status != 0 || size == 0 || size > size_of::<ffi::AudioBufferList<8>>() {
            return None;
        }
        let mut list = std::mem::MaybeUninit::<ffi::AudioBufferList<8>>::zeroed();
        let mut block: CFTypeRef = std::ptr::null();
        let status = ffi::CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(
            sample,
            std::ptr::null_mut(),
            list.as_mut_ptr().cast(),
            size,
            std::ptr::null(),
            std::ptr::null(),
            ffi::kCMSampleBufferFlag_AudioBufferList_Assure16ByteAlignment,
            &mut block,
        );
        if status != 0 {
            return None;
        }
        // Holds the samples until they are copied.
        let _block = Cf::owned(block);
        let list = list.assume_init();
        let channels = format.mChannelsPerFrame.max(1) as usize;
        let planar = format.mFormatFlags & ffi::kAudioFormatFlagIsNonInterleaved != 0;
        let float = format.mFormatFlags & ffi::kAudioFormatFlagIsFloat != 0;
        let bytes = (format.mBitsPerChannel / 8) as usize;
        if !(float && bytes == 4 || !float && bytes == 2 && format.mFormatFlags & ffi::kAudioFormatFlagIsSignedInteger != 0) {
            return None;
        }
        let buffers = &list.mBuffers[..(list.mNumberBuffers as usize).min(8)];
        let read = |channel: usize, frame: usize| -> f32 {
            let (buffer, index) =
                if planar { (buffers.get(channel), frame) } else { (buffers.first(), frame * channels + channel) };
            let Some(buffer) = buffer else { return 0.0 };
            if buffer.mData.is_null() || (index + 1) * bytes > buffer.mDataByteSize as usize {
                return 0.0;
            }
            if float {
                *buffer.mData.cast::<f32>().add(index)
            } else {
                *buffer.mData.cast::<i16>().add(index) as f32 / 32768.0
            }
        };
        let mut pcm = Vec::with_capacity(frames * 2);
        for frame in 0..frames {
            pcm.push(read(0, frame));
            pcm.push(read(1.min(channels - 1), frame));
        }
        Some(pcm)
    }
}

define_class!(
    #[unsafe(super(NSObject))]
    #[ivars = Arc<Shared>]
    struct Output;

    unsafe impl NSObjectProtocol for Output {}

    unsafe impl SCStreamOutput for Output {
        #[unsafe(method(stream:didOutputSampleBuffer:ofType:))]
        fn did_output(&self, _stream: &SCStream, sample: &CMSampleBuffer, kind: SCStreamOutputType) {
            self.ivars().arrive(sample, kind);
        }
    }

    unsafe impl SCStreamDelegate for Output {
        #[unsafe(method(stream:didStopWithError:))]
        fn did_stop(&self, _stream: &SCStream, error: &NSError) {
            let message = error.localizedDescription().to_string();
            self.ivars().failed.lock().unwrap().get_or_insert(message);
        }
    }
);

impl Output {
    fn new(shared: Arc<Shared>) -> Retained<Self> {
        let this = Self::alloc().set_ivars(shared);
        // SAFETY: NSObject's plain initializer.
        unsafe { msg_send![super(this), init] }
    }
}

/// Moves objects to the thread waiting on a completion handler.
struct Sendable<T>(T);

// SAFETY: The objects are only handed over, never used on two threads at once.
unsafe impl<T> Send for Sendable<T> {}

fn reason(error: *mut NSError) -> String {
    // SAFETY: Null or a live error from the framework.
    unsafe { error.as_ref() }.map_or_else(|| "no reason given".into(), |e| e.localizedDescription().to_string())
}

fn shareable() -> Result<Retained<SCShareableContent>> {
    let (tx, rx) = mpsc::sync_channel(1);
    let handler = RcBlock::new(move |content: *mut SCShareableContent, error: *mut NSError| {
        // SAFETY: Null or a live object, retained before the handler returns.
        let result = match unsafe { Retained::retain(content) } {
            Some(content) => Ok(Sendable(content)),
            None => Err(reason(error)),
        };
        let _ = tx.send(result);
    });
    // SAFETY: The handler is copied by the call.
    unsafe {
        SCShareableContent::getShareableContentExcludingDesktopWindows_onScreenWindowsOnly_completionHandler(
            false, true, &handler,
        );
    }
    match rx.recv_timeout(Duration::from_secs(10)) {
        Ok(Ok(content)) => Ok(content.0),
        Ok(Err(message)) => Err(Error::Os { context: "Listing what can be captured", message }),
        Err(_) => Err(Error::Stopped("the capture service")),
    }
}

/// A display or window found and measured.
pub(crate) struct Target {
    filter: Retained<SCContentFilter>,
    /// Physical pixels.
    pub size: (u32, u32),
    /// Physical pixels per point.
    scale: f64,
    display: bool,
    follow: Option<Follow>,
}

// SAFETY: Content filters are immutable once made.
unsafe impl Send for Target {}

/// A window recorded in part, followed as it moves and changes size.
#[derive(Clone, Copy)]
struct Follow {
    id: u32,
    /// Where the window is, in points.
    frame: CGRect,
    /// The display's origin when the window is cut out of its display,
    /// `None` when the window is recorded alone.
    display: Option<CGPoint>,
    /// Points cut off the top: the title bar.
    inset: f64,
}

impl Follow {
    /// The stream's source rectangle for the window at `frame`.
    fn rect(&self, frame: CGRect) -> CGRect {
        let inset = self.inset.min(frame.size.height / 2.0);
        let origin = match self.display {
            Some(display) => CGPoint { x: frame.origin.x - display.x, y: frame.origin.y - display.y + inset },
            None => CGPoint { x: 0.0, y: inset },
        };
        CGRect { origin, size: CGSize { width: frame.size.width, height: frame.size.height - inset } }
    }
}

/// Where window `id` is now, in points, from the window server.
fn window_frame(id: u32) -> Option<CGRect> {
    // SAFETY: A list the call returns, read within its count; the
    // dictionary belongs to it.
    unsafe {
        let list = Cf::owned(ffi::CGWindowListCopyWindowInfo(ffi::WINDOW_LIST_INCLUDING, id))?;
        if ffi::CFArrayGetCount(list.0) < 1 {
            return None;
        }
        let bounds = ffi::CFDictionaryGetValue(ffi::CFArrayGetValueAtIndex(list.0, 0), ffi::kCGWindowBounds);
        let mut rect = CGRect { origin: CGPoint { x: 0.0, y: 0.0 }, size: CGSize { width: 0.0, height: 0.0 } };
        (!bounds.is_null() && ffi::CGRectMakeWithDictionaryRepresentation(bounds, &mut rect)).then_some(rect)
    }
}

/// Height of the system's standard title bar, in points.
fn title_bar() -> f64 {
    let Some(class) = AnyClass::get(c"NSWindow") else { return 28.0 };
    let content = CGRect { origin: CGPoint { x: 0.0, y: 0.0 }, size: CGSize { width: 400.0, height: 400.0 } };
    // `NSWindowStyleMaskTitled`.
    let titled = 1usize;
    // SAFETY: A class method that only measures.
    let frame: CGRect = unsafe { msg_send![class, frameRectForContentRect: content, styleMask: titled] };
    let height = frame.size.height - content.size.height;
    if (1.0..100.0).contains(&height) { height } else { 28.0 }
}

fn contains(rect: CGRect, (x, y): (f64, f64)) -> bool {
    x >= rect.origin.x && y >= rect.origin.y && x < rect.origin.x + rect.size.width && y < rect.origin.y + rect.size.height
}

impl Target {
    /// `client_area` cuts off a window's title bar; `secondary` records the
    /// window's app on its display, cut to the window, so its menus and
    /// pop-ups show.
    pub fn find(source: Source, client_area: bool, secondary: bool) -> Result<Self> {
        // SAFETY: Plain queries; the request shows the system prompt once.
        if !unsafe { ffi::CGPreflightScreenCaptureAccess() } {
            unsafe { ffi::CGRequestScreenCaptureAccess() };
            return Err(Error::Os {
                context: "Capturing the screen",
                message: "screen recording isn't allowed for this app; allow it in System Settings, \
                          Privacy & Security, Screen & System Audio Recording"
                    .into(),
            });
        }
        let content = shareable()?;
        // SAFETY: Objects from the capture service, used as documented.
        unsafe {
            let (filter, points, display, follow) = match source {
                Source::PrimaryMonitor | Source::Monitor(_) => {
                    let id = match source {
                        Source::Monitor(id) => id,
                        _ => ffi::CGMainDisplayID(),
                    };
                    let display = content
                        .displays()
                        .iter()
                        .find(|d| d.displayID() == id)
                        .ok_or_else(|| Error::Unsupported(format!("no display {id} to capture")))?;
                    let filter = SCContentFilter::initWithDisplay_excludingWindows(
                        SCContentFilter::alloc(),
                        &display,
                        &NSArray::new(),
                    );
                    (filter, (display.width() as f64, display.height() as f64), true, None)
                }
                Source::Window(id) => {
                    let window = content
                        .windows()
                        .iter()
                        .find(|w| w.windowID() == id)
                        .ok_or_else(|| Error::Unsupported(format!("no window {id} to capture")))?;
                    let frame = window.frame();
                    let centre = (frame.origin.x + frame.size.width / 2.0, frame.origin.y + frame.size.height / 2.0);
                    let displays = content.displays();
                    let full_screen = displays.iter().any(|d| {
                        let f = d.frame();
                        (f.origin.x, f.origin.y, f.size.width, f.size.height)
                            == (frame.origin.x, frame.origin.y, frame.size.width, frame.size.height)
                    });
                    let inset = if client_area && window.windowLayer() == 0 && !full_screen { title_bar() } else { 0.0 };
                    let follow = Follow { id, frame, display: None, inset };
                    let (filter, follow) = if secondary {
                        let display = displays
                            .iter()
                            .find(|d| contains(d.frame(), centre))
                            .or_else(|| displays.firstObject())
                            .ok_or_else(|| Error::Unsupported("no display to capture the window on".into()))?;
                        let app = window
                            .owningApplication()
                            .ok_or_else(|| Error::Unsupported(format!("window {id} has no app")))?;
                        let pid = app.processID();
                        // The app's other windows stay out; its menus and pop-ups come in.
                        let others: Vec<Retained<SCWindow>> = content
                            .windows()
                            .iter()
                            .filter(|w| {
                                w.windowID() != id
                                    && w.windowLayer() == 0
                                    && w.owningApplication().is_some_and(|a| a.processID() == pid)
                            })
                            .collect();
                        let filter = SCContentFilter::initWithDisplay_includingApplications_exceptingWindows(
                            SCContentFilter::alloc(),
                            &display,
                            &NSArray::from_retained_slice(&[app]),
                            &NSArray::from_retained_slice(&others),
                        );
                        (filter, Follow { display: Some(display.frame().origin), ..follow })
                    } else {
                        (SCContentFilter::initWithDesktopIndependentWindow(SCContentFilter::alloc(), &window), follow)
                    };
                    let rect = follow.rect(frame);
                    let follow = (secondary || follow.inset > 0.0).then_some(follow);
                    (filter, (rect.size.width, rect.size.height), false, follow)
                }
            };
            // The filter's own measure, where the system has it, includes the pixel scale.
            let (points, scale) = if SCShareableContent::class().metaclass().responds_to(sel!(infoForFilter:)) {
                let info = SCShareableContent::infoForFilter(&filter);
                let rect = info.contentRect();
                let measured = if follow.is_some() { points } else { (rect.size.width, rect.size.height) };
                (measured, info.pointPixelScale() as f64)
            } else {
                (points, 1.0)
            };
            let scale = if scale > 0.0 { scale } else { 1.0 };
            let size = ((points.0 * scale).round().max(2.0) as u32, (points.1 * scale).round().max(2.0) as u32);
            Ok(Self { filter, size, scale, display, follow })
        }
    }
}

#[derive(Clone)]
pub(crate) struct Options {
    pub size: (u32, u32),
    pub fps: u32,
    pub cursor: bool,
    /// Part of a display, in its physical pixels.
    pub area: Option<(u32, u32, u32, u32)>,
    pub system_audio: bool,
    pub microphone: bool,
    pub exclude_own_audio: bool,
    pub audio_rate: u32,
    /// Frames come in on a user-interactive queue.
    pub high_priority: bool,
}

pub(crate) struct Capture {
    stream: Retained<SCStream>,
    config: Retained<SCStreamConfiguration>,
    /// The area recorded, the display's size, both in physical pixels, and
    /// pixels per point.
    area: Option<(u32, u32, u32, u32)>,
    bounds: (u32, u32),
    scale: f64,
    /// The window followed and the source rectangle last set for it.
    follow: Option<(Follow, CGRect)>,
    stopped: std::sync::atomic::AtomicBool,
    _output: Retained<Output>,
    _queue: DispatchRetained<DispatchQueue>,
    pub shared: Arc<Shared>,
}

// SAFETY: The stream is only started and stopped, which any thread may do.
unsafe impl Send for Capture {}

impl Capture {
    pub fn start(target: &Target, options: &Options, shared: Arc<Shared>) -> Result<Self> {
        // SAFETY: Objects made here and used as documented.
        unsafe {
            let config = SCStreamConfiguration::new();
            config.setWidth(options.size.0 as usize);
            config.setHeight(options.size.1 as usize);
            config.setMinimumFrameInterval(CMTime {
                value: 1,
                timescale: options.fps.max(1) as i32,
                flags: CMTimeFlags::Valid,
                epoch: 0,
            });
            config.setPixelFormat(ffi::kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange);
            config.setShowsCursor(options.cursor);
            config.setQueueDepth(5);
            let follow = target.follow.map(|follow| {
                let rect = follow.rect(window_frame(follow.id).unwrap_or(follow.frame));
                config.setSourceRect(rect);
                (follow, rect)
            });
            if let Some((x, y, width, height)) = options.area {
                if !target.display {
                    return Err(Error::Unsupported("an area is recorded only from a display".into()));
                }
                let s = target.scale;
                config.setSourceRect(CGRect {
                    origin: CGPoint { x: x as f64 / s, y: y as f64 / s },
                    size: CGSize { width: width as f64 / s, height: height as f64 / s },
                });
            }
            if options.system_audio || options.microphone {
                if !config.respondsToSelector(sel!(setCapturesAudio:)) {
                    return Err(Error::Unsupported("recording sound needs macOS 13 or later".into()));
                }
                config.setSampleRate(options.audio_rate as isize);
                config.setChannelCount(2);
            }
            if options.system_audio {
                config.setCapturesAudio(true);
                config.setExcludesCurrentProcessAudio(options.exclude_own_audio);
            }
            if options.microphone {
                if !config.respondsToSelector(sel!(setCaptureMicrophone:)) {
                    return Err(Error::Unsupported("recording the microphone needs macOS 15 or later".into()));
                }
                config.setCaptureMicrophone(true);
            }

            let output = Output::new(shared.clone());
            let stream = SCStream::initWithFilter_configuration_delegate(
                SCStream::alloc(),
                &target.filter,
                &config,
                Some(ProtocolObject::from_ref(&*output)),
            );
            let attribute =
                options.high_priority.then(|| DispatchQueueAttr::with_qos_class(None, DispatchQoS::UserInteractive, 0));
            let queue = DispatchQueue::new("telecine capture", attribute.as_deref());
            let mut kinds = vec![SCStreamOutputType::Screen];
            if options.system_audio {
                kinds.push(SCStreamOutputType::Audio);
            }
            if options.microphone {
                kinds.push(SCStreamOutputType::Microphone);
            }
            for kind in kinds {
                stream
                    .addStreamOutput_type_sampleHandlerQueue_error(ProtocolObject::from_ref(&*output), kind, Some(&queue))
                    .map_err(|e| Error::Os { context: "Starting capture", message: reason(Retained::as_ptr(&e).cast_mut()) })?;
            }
            wait(|handler| stream.startCaptureWithCompletionHandler(Some(handler)), "Starting capture")?;
            Ok(Self {
                stream,
                config,
                area: options.area,
                bounds: target.size,
                scale: target.scale,
                follow,
                stopped: Default::default(),
                _output: output,
                _queue: queue,
                shared,
            })
        }
    }

    /// The area recorded, where it is now.
    pub fn area(&self) -> Option<(u32, u32, u32, u32)> {
        self.area
    }

    /// Moves the area to `x`, `y` of the display, stopping at its edges.
    pub fn move_to(&mut self, x: u32, y: u32) -> Result<()> {
        let Some((_, _, width, height)) = self.area else { return Ok(()) };
        let x = x.min(self.bounds.0.saturating_sub(width));
        let y = y.min(self.bounds.1.saturating_sub(height));
        let s = self.scale;
        // SAFETY: A running stream and its own configuration.
        unsafe {
            self.config.setSourceRect(CGRect {
                origin: CGPoint { x: x as f64 / s, y: y as f64 / s },
                size: CGSize { width: width as f64 / s, height: height as f64 / s },
            });
            wait(|handler| self.stream.updateConfiguration_completionHandler(&self.config, Some(handler)), "Moving the area")?;
        }
        self.area = Some((x, y, width, height));
        Ok(())
    }

    /// Keeps a window recorded in part in view after it moved or changed size.
    pub fn follow(&mut self) -> Result<()> {
        let Some((follow, last)) = self.follow else { return Ok(()) };
        let Some(frame) = window_frame(follow.id) else { return Ok(()) };
        let rect = follow.rect(frame);
        let same = |a: CGRect, b: CGRect| {
            (a.origin.x, a.origin.y, a.size.width, a.size.height) == (b.origin.x, b.origin.y, b.size.width, b.size.height)
        };
        if same(rect, last) {
            return Ok(());
        }
        // SAFETY: A running stream and its own configuration.
        unsafe {
            self.config.setSourceRect(rect);
            wait(|handler| self.stream.updateConfiguration_completionHandler(&self.config, Some(handler)), "Following the window")?;
        }
        self.follow = Some((follow, rect));
        Ok(())
    }

    pub fn stop(&self) {
        self.stopped.store(true, Ordering::Release);
        // SAFETY: A started stream.
        let _ = wait(|handler| unsafe { self.stream.stopCaptureWithCompletionHandler(Some(handler)) }, "Stopping capture");
        // Ends the audio threads' input.
        self.shared.system.lock().unwrap().take();
        self.shared.microphone.lock().unwrap().take();
    }
}

/// What a sound-only capture hears.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Heard {
    /// Everything the system plays.
    System,
    /// The apps of a process and its children.
    Programs(u32),
    /// Everything but them.
    AllBut(u32),
}

/// The parent of process `pid`.
fn parent(pid: u32) -> Option<u32> {
    unsafe extern "C" {
        fn proc_pidinfo(pid: i32, flavor: i32, arg: u64, buffer: *mut c_void, size: i32) -> i32;
    }
    // `struct proc_bsdinfo`, whose parent id is its fifth field.
    const BSD_INFO: i32 = 3;
    let mut info = [0u64; 17];
    // SAFETY: A buffer of the struct's exact size, 136 bytes.
    let got = unsafe { proc_pidinfo(pid as i32, BSD_INFO, 0, info.as_mut_ptr().cast(), 136) };
    (got == 136).then(|| (info[2] & 0xffff_ffff) as u32)
}

/// Whether process `pid` is `root` or one of its children.
fn descends_from(mut pid: u32, root: u32) -> bool {
    for _ in 0..64 {
        if pid == root {
            return true;
        }
        match parent(pid) {
            Some(up) if up > 1 && up != pid => pid = up,
            _ => return false,
        }
    }
    false
}

impl Capture {
    /// A capture of sound alone, into `tx`. A stream needs a picture too: the
    /// main display's is asked for at its smallest, once a second, and left
    /// unused.
    pub fn sound(heard: Heard, rate: u32, exclude_own: bool, tx: Sender<AudioChunk>) -> Result<Self> {
        // SAFETY: A plain query.
        if !unsafe { ffi::CGPreflightScreenCaptureAccess() } {
            // SAFETY: Shows the system prompt once.
            unsafe { ffi::CGRequestScreenCaptureAccess() };
            return Err(Error::Os {
                context: "Recording sound",
                message: "screen and system audio recording isn't allowed for this app; allow it in System Settings, \
                          Privacy & Security, Screen & System Audio Recording"
                    .into(),
            });
        }
        let content = shareable()?;
        let shared = Arc::new(Shared::new());
        *shared.system.lock().unwrap() = Some(tx);
        // SAFETY: Objects from the capture service, used as documented.
        unsafe {
            let main = ffi::CGMainDisplayID();
            let display = content
                .displays()
                .iter()
                .find(|d| d.displayID() == main)
                .or_else(|| content.displays().firstObject())
                .ok_or_else(|| Error::Unsupported("no display to capture with".into()))?;
            let apps = |root: u32| -> Result<Retained<NSArray<SCRunningApplication>>> {
                let found: Vec<_> =
                    content.applications().iter().filter(|a| descends_from(a.processID() as u32, root)).collect();
                if found.is_empty() {
                    return Err(Error::Unsupported(format!("no app of process {root} to record")));
                }
                Ok(NSArray::from_retained_slice(&found))
            };
            let filter = match heard {
                Heard::System => {
                    SCContentFilter::initWithDisplay_excludingWindows(SCContentFilter::alloc(), &display, &NSArray::new())
                }
                Heard::Programs(root) => {
                    let apps = apps(root)?;
                    SCContentFilter::initWithDisplay_includingApplications_exceptingWindows(
                        SCContentFilter::alloc(),
                        &display,
                        &apps,
                        &NSArray::new(),
                    )
                }
                Heard::AllBut(root) => {
                    let apps = apps(root)?;
                    SCContentFilter::initWithDisplay_excludingApplications_exceptingWindows(
                        SCContentFilter::alloc(),
                        &display,
                        &apps,
                        &NSArray::new(),
                    )
                }
            };
            let config = SCStreamConfiguration::new();
            if !config.respondsToSelector(sel!(setCapturesAudio:)) {
                return Err(Error::Unsupported("recording sound needs macOS 13 or later".into()));
            }
            config.setWidth(2);
            config.setHeight(2);
            config.setMinimumFrameInterval(CMTime { value: 1, timescale: 1, flags: CMTimeFlags::Valid, epoch: 0 });
            config.setCapturesAudio(true);
            config.setExcludesCurrentProcessAudio(exclude_own);
            config.setSampleRate(rate as isize);
            config.setChannelCount(2);
            let output = Output::new(shared.clone());
            let stream = SCStream::initWithFilter_configuration_delegate(
                SCStream::alloc(),
                &filter,
                &config,
                Some(ProtocolObject::from_ref(&*output)),
            );
            let queue = DispatchQueue::new("telecine sound capture", None);
            stream
                .addStreamOutput_type_sampleHandlerQueue_error(
                    ProtocolObject::from_ref(&*output),
                    SCStreamOutputType::Audio,
                    Some(&queue),
                )
                .map_err(|e| Error::Os { context: "Recording sound", message: reason(Retained::as_ptr(&e).cast_mut()) })?;
            wait(|handler| stream.startCaptureWithCompletionHandler(Some(handler)), "Recording sound")?;
            Ok(Self {
                stream,
                config,
                area: None,
                bounds: (2, 2),
                scale: 1.0,
                follow: None,
                stopped: Default::default(),
                _output: output,
                _queue: queue,
                shared,
            })
        }
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        if !self.stopped.swap(true, Ordering::AcqRel) {
            self.stop();
        }
    }
}

/// Calls `start` with a completion handler and waits for it.
fn wait(start: impl FnOnce(&block2::DynBlock<dyn Fn(*mut NSError)>), context: &'static str) -> Result<()> {
    let (tx, rx) = mpsc::sync_channel(1);
    let handler = RcBlock::new(move |error: *mut NSError| {
        let _ = tx.send((!error.is_null()).then(|| reason(error)));
    });
    start(&handler);
    match rx.recv_timeout(Duration::from_secs(10)) {
        Ok(None) => Ok(()),
        Ok(Some(message)) => Err(Error::Os { context, message }),
        Err(_) => Err(Error::Stopped("the capture service")),
    }
}
