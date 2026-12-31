//! Screen and window capture with Windows.Graphics.Capture.
//!
//! Each captured frame is copied into one texture on the GPU and released at
//! once, so the capture pool never runs dry. The frame pacer reads that texture
//! at the output rate; the GPU runs both in submission order, so no frame tears.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use windows::core::Interface;
use windows::Foundation::{TimeSpan, TypedEventHandler};
use windows::Graphics::Capture::{Direct3D11CaptureFramePool, GraphicsCaptureItem, GraphicsCaptureSession};
use windows::Graphics::DirectX::DirectXPixelFormat;
use windows::Graphics::SizeInt32;
use windows::Win32::Foundation::{HWND, POINT, RECT};
use windows::Win32::Graphics::Direct3D11::{
    ID3D11Device, ID3D11DeviceContext, ID3D11Texture2D, D3D11_BIND_RENDER_TARGET, D3D11_BIND_SHADER_RESOURCE, D3D11_BOX,
    D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dwm::{DwmGetWindowAttribute, DWMWA_EXTENDED_FRAME_BOUNDS};
use windows::Win32::Graphics::Gdi::{ClientToScreen, MonitorFromPoint, HMONITOR, MONITOR_DEFAULTTOPRIMARY};
use windows::Win32::System::WinRT::Direct3D11::IDirect3DDxgiInterfaceAccess;
use windows::Win32::System::WinRT::Graphics::Capture::IGraphicsCaptureItemInterop;
use windows::Win32::UI::HiDpi::{SetThreadDpiAwarenessContext, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2};
use windows::Win32::UI::WindowsAndMessaging::{GetClientRect, IsIconic};

use crate::error::{Context, Error, Result};
use crate::clock::HNS_PER_SEC;
use crate::gpu::Gpu;
use crate::gpu_timer::GpuTimer;
use crate::mf::Mta;

/// What to record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// The primary monitor.
    PrimaryMonitor,
    /// A monitor by its `HMONITOR`.
    Monitor(isize),
    /// A window by its `HWND`.
    Window(isize),
}

impl Source {
    fn item(self) -> Result<GraphicsCaptureItem> {
        let interop = windows::core::factory::<GraphicsCaptureItem, IGraphicsCaptureItemInterop>()
            .context("Loading the capture API")?;
        // SAFETY: The handles are passed through to the capture API, which validates them.
        unsafe {
            match self {
                Self::PrimaryMonitor => {
                    let monitor = MonitorFromPoint(POINT { x: 0, y: 0 }, MONITOR_DEFAULTTOPRIMARY);
                    interop.CreateForMonitor(monitor).context("Capturing the primary monitor")
                }
                Self::Monitor(handle) => {
                    interop.CreateForMonitor(HMONITOR(handle as _)).context("Capturing the monitor")
                }
                Self::Window(handle) => interop.CreateForWindow(HWND(handle as _)).context("Capturing the window"),
            }
        }
    }
}

/// The latest captured frame.
pub(crate) struct Latest {
    pub texture: Option<ID3D11Texture2D>,
    /// Size of the content in `texture`, which can be larger.
    pub size: (u32, u32),
    /// Changes whenever `texture` is replaced.
    pub generation: u64,
}

pub(crate) struct Shared {
    pub latest: Mutex<Latest>,
    pub arrived: AtomicU64,
    /// GPU time of the per-frame copies.
    pub copy_timer: Mutex<Option<GpuTimer>>,
    /// Where a fixed area starts now, packed as `left << 32 | top`.
    pub area_origin: AtomicU64,
}

impl Shared {
    /// Moves a fixed area; its size stays.
    pub fn move_area(&self, left: u32, top: u32) {
        self.area_origin.store((left as u64) << 32 | top as u64, Ordering::Relaxed);
    }

    /// The fixed area where it is now, kept inside a `content`-sized frame.
    fn area(&self, fixed: Option<Crop>, content: SizeInt32) -> Option<Crop> {
        let origin = self.area_origin.load(Ordering::Relaxed);
        let (width, height) = (content.Width.max(0) as u32, content.Height.max(0) as u32);
        fixed.map(|crop| Crop {
            left: ((origin >> 32) as u32).min(width.saturating_sub(crop.width)),
            top: (origin as u32).min(height.saturating_sub(crop.height)),
            ..crop
        })
    }
}

// SAFETY: The texture sits behind the mutex and its device is multithread-protected.
unsafe impl Send for Shared {}
// SAFETY: As above.
unsafe impl Sync for Shared {}

pub(crate) struct Capture {
    pub shared: Arc<Shared>,
    pub size: (u32, u32),
    source: Source,
    options: CaptureOptions,
    session: Mutex<Session>,
}

struct Session {
    session: GraphicsCaptureSession,
    pool: Direct3D11CaptureFramePool,
}

impl Session {
    fn close(&self) {
        let _ = self.session.Close();
        let _ = self.pool.Close();
    }
}

/// How to capture; see [`Capture::start`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct CaptureOptions {
    pub cursor: bool,
    pub fps: u32,
    pub client_area: bool,
    pub area: Option<(u32, u32, u32, u32)>,
    pub secondary_windows: Option<bool>,
}

/// A window's client area inside its captured frame, in physical pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Crop {
    left: u32,
    top: u32,
    width: u32,
    height: u32,
}

/// Where the client area sits in the frame, which is the window's visible bounds.
fn client_crop(hwnd: HWND) -> Option<Crop> {
    // SAFETY: Plain queries on a window handle; a stale handle only makes them fail.
    unsafe {
        // Physical pixels, whatever the process DPI awareness is.
        let previous = SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        let query = || {
            let mut frame = RECT::default();
            DwmGetWindowAttribute(
                hwnd,
                DWMWA_EXTENDED_FRAME_BOUNDS,
                &mut frame as *mut RECT as *mut _,
                std::mem::size_of::<RECT>() as u32,
            )
            .ok()?;
            let mut client = RECT::default();
            GetClientRect(hwnd, &mut client).ok()?;
            let mut origin = POINT::default();
            ClientToScreen(hwnd, &mut origin).ok().ok()?;
            let (left, top) = (origin.x - frame.left, origin.y - frame.top);
            (client.right > 0 && client.bottom > 0 && left >= 0 && top >= 0).then_some(Crop {
                left: left as u32,
                top: top as u32,
                width: client.right as u32,
                height: client.bottom as u32,
            })
        };
        let crop = query();
        if !previous.is_invalid() {
            SetThreadDpiAwarenessContext(previous);
        }
        crop
    }
}

impl Capture {
    /// `client_area`: for a window, record only its client area, without the title bar and borders.
    /// `area`: record only this `(x, y, width, height)` of the source instead.
    pub fn start(gpu: &Gpu, source: Source, options: &CaptureOptions) -> Result<Self> {
        let fixed = options.area.map(|(left, top, width, height)| Crop { left, top, width, height });
        let shared = Arc::new(Shared {
            latest: Mutex::new(Latest { texture: None, size: (0, 0), generation: 0 }),
            arrived: AtomicU64::new(0),
            copy_timer: Mutex::new(GpuTimer::new(&gpu.device)),
            area_origin: AtomicU64::new(fixed.map_or(0, |c| (c.left as u64) << 32 | c.top as u64)),
        });
        let (session, size) = open(gpu, source, options, &shared)?;
        let first_crop = match source {
            Source::Window(handle) if options.client_area && fixed.is_none() => client_crop(HWND(handle as _)),
            _ => fixed,
        };
        let size = match first_crop {
            Some(crop) => (crop.width, crop.height),
            None => (size.Width as u32, size.Height as u32),
        };
        Ok(Self {
            shared,
            size: (size.0.max(2), size.1.max(2)),
            source,
            options: *options,
            session: Mutex::new(session),
        })
    }

    /// Opens a new capture session in place of the running one, which keeps going
    /// if this fails. Frames go on landing in the same shared texture.
    pub fn restart(&self, gpu: &Gpu) -> Result<()> {
        let (session, _) = open(gpu, self.source, &self.options, &self.shared)?;
        let old = std::mem::replace(&mut *self.session.lock().unwrap(), session);
        old.close();
        Ok(())
    }

    pub fn stop(&self) {
        self.session.lock().unwrap().close();
    }
}

/// Starts capturing `source` into `shared` and returns the session and the source's size.
fn open(gpu: &Gpu, source: Source, options: &CaptureOptions, shared: &Arc<Shared>) -> Result<(Session, SizeInt32)> {
    let CaptureOptions { cursor, fps, client_area, area, secondary_windows } = *options;
    if let Source::Window(handle) = source
        && unsafe { IsIconic(HWND(handle as _)) }.as_bool()
    {
        return Err(Error::Unsupported("the window is minimized".into()));
    }
    let item = source.item()?;
    let size = item.Size()?;
    let window = match source {
        Source::Window(handle) if client_area => Some(Mta(HWND(handle as _))),
        _ => None,
    };
    let fixed = area.map(|(left, top, width, height)| Crop { left, top, width, height });
    let format = DirectXPixelFormat::B8G8R8A8UIntNormalized;
    let pool = Direct3D11CaptureFramePool::CreateFreeThreaded(&gpu.winrt, format, 2, size)
        .context("Creating the capture frame pool")?;

    let handler = {
        let shared = shared.clone();
        // The device is multithread-protected, so the callback thread may use it.
        let gpu = Mta((gpu.device.clone(), gpu.context.clone(), gpu.winrt.clone()));
        let pool_size = Mutex::new(size);
        TypedEventHandler::<Direct3D11CaptureFramePool, windows::core::IInspectable>::new(move |pool, _| {
            let (device, context, winrt) = gpu.get();
            let Some(pool) = pool.as_ref() else { return Ok(()) };
            let Ok(frame) = pool.TryGetNextFrame() else { return Ok(()) };
            let content = frame.ContentSize()?;
            let surface: ID3D11Texture2D =
                unsafe { frame.Surface()?.cast::<IDirect3DDxgiInterfaceAccess>()?.GetInterface()? };
            let crop = shared.area(fixed, content).or_else(|| window.as_ref().and_then(|hwnd| client_crop(*hwnd.get())));
            let result = store(&shared, device, context, &surface, content, crop);
            drop(frame);
            let mut pool_size = pool_size.lock().unwrap();
            if (content.Width, content.Height) != (pool_size.Width, pool_size.Height)
                && content.Width > 0
                && content.Height > 0
            {
                *pool_size = content;
                pool.Recreate(winrt, format, 2, content)?;
            }
            result
        })
    };
    pool.FrameArrived(&handler).context("Listening for frames")?;

    let session = pool.CreateCaptureSession(&item).context("Creating the capture session")?;
    let _ = session.SetIsCursorCaptureEnabled(cursor);
    if let Some(on) = secondary_windows {
        // Windows 11 24H2 and later.
        let _ = session.SetIncludeSecondaryWindows(on);
    }
    // Windows 11 draws a yellow border unless this is off.
    let _ = session.SetIsBorderRequired(false);
    // Windows 11 24H2+: copy no faster than we record, however fast the game draws.
    let _ = session.SetMinUpdateInterval(TimeSpan { duration: HNS_PER_SEC / fps.max(1) as i64 });
    session.StartCapture().context("Starting capture")?;
    Ok((Session { session, pool }, size))
}

impl Drop for Capture {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Copies the frame's content into the shared texture, growing it when needed.
fn store(
    shared: &Shared,
    device: &ID3D11Device,
    context: &ID3D11DeviceContext,
    surface: &ID3D11Texture2D,
    content: SizeInt32,
    crop: Option<Crop>,
) -> windows::core::Result<()> {
    let mut desc = D3D11_TEXTURE2D_DESC::default();
    unsafe { surface.GetDesc(&mut desc) };
    let full_width = (content.Width.max(1) as u32).min(desc.Width);
    let full_height = (content.Height.max(1) as u32).min(desc.Height);
    // Mid-resize the frame and the window can disagree; keep the crop inside the frame.
    let (left, top, width, height) = match crop {
        Some(c) if c.left < full_width && c.top < full_height => {
            (c.left, c.top, c.width.min(full_width - c.left), c.height.min(full_height - c.top))
        }
        _ => (0, 0, full_width, full_height),
    };

    let mut latest = shared.latest.lock().unwrap();
    let fits = latest.texture.as_ref().is_some_and(|texture| {
        let mut current = D3D11_TEXTURE2D_DESC::default();
        unsafe { texture.GetDesc(&mut current) };
        current.Width == width && current.Height == height
    });
    if !fits {
        let desc = D3D11_TEXTURE2D_DESC {
            Width: width,
            Height: height,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_B8G8R8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: (D3D11_BIND_RENDER_TARGET.0 | D3D11_BIND_SHADER_RESOURCE.0) as u32,
            CPUAccessFlags: 0,
            MiscFlags: 0,
        };
        let mut texture = None;
        unsafe { device.CreateTexture2D(&desc, None, Some(&mut texture))? };
        latest.texture = texture;
        latest.generation += 1;
    }
    latest.size = (width, height);
    if let Some(texture) = &latest.texture {
        let region = D3D11_BOX { left, top, front: 0, right: left + width, bottom: top + height, back: 1 };
        let copy = || unsafe { context.CopySubresourceRegion(texture, 0, 0, 0, 0, surface, 0, Some(&region)) };
        match shared.copy_timer.lock().unwrap().as_mut() {
            Some(timer) => timer.time(context, copy),
            None => copy(),
        }
    }
    shared.arrived.fetch_add(1, Ordering::Release);
    Ok(())
}
