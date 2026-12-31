//! The D3D11 device shared by capture, conversion and the encoder.

use windows::core::Interface;
use windows::Graphics::DirectX::Direct3D11::IDirect3DDevice;
use windows::Win32::Foundation::{HMODULE, LUID};
use windows::Win32::Graphics::Direct3D::{D3D_DRIVER_TYPE_UNKNOWN, D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_11_1};
use windows::Win32::Graphics::Direct3D11::{
    D3D11CreateDevice, ID3D11Device, ID3D11DeviceContext, ID3D11Multithread, D3D11_CREATE_DEVICE_BGRA_SUPPORT,
    D3D11_CREATE_DEVICE_VIDEO_SUPPORT, D3D11_SDK_VERSION,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, IDXGIAdapter1, IDXGIDevice, IDXGIFactory6, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
};
use windows::Win32::Media::MediaFoundation::{IMFDXGIDeviceManager, MFCreateDXGIDeviceManager};
use windows::Win32::System::WinRT::Direct3D11::CreateDirect3D11DeviceFromDXGIDevice;
use windows::Wdk::Graphics::Direct3D::{
    D3DKMTSetProcessSchedulingPriorityClass, D3DKMT_SCHEDULINGPRIORITYCLASS, D3DKMT_SCHEDULINGPRIORITYCLASS_HIGH,
    D3DKMT_SCHEDULINGPRIORITYCLASS_REALTIME,
};
use windows::Win32::System::Threading::GetCurrentProcess;

use crate::error::{Context, Error, Result};

/// How the GPU scheduler treats this process's work against the game's.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum GpuPriority {
    /// Leave the process priority alone.
    Normal,
    /// Ahead of normal processes. Works without administrator rights.
    #[default]
    High,
    /// Ahead of everything, like OBS when run as administrator. Falls back to
    /// `High` without the rights for it.
    Realtime,
}

/// Applies `wanted` to the whole process and returns what took effect.
pub(crate) fn set_priority(wanted: GpuPriority) -> GpuPriority {
    let apply = |class: D3DKMT_SCHEDULINGPRIORITYCLASS| {
        // SAFETY: Changes only this process's GPU scheduling class.
        unsafe { D3DKMTSetProcessSchedulingPriorityClass(GetCurrentProcess(), class) }.is_ok()
    };
    match wanted {
        GpuPriority::Normal => GpuPriority::Normal,
        GpuPriority::Realtime if apply(D3DKMT_SCHEDULINGPRIORITYCLASS_REALTIME) => GpuPriority::Realtime,
        _ if apply(D3DKMT_SCHEDULINGPRIORITYCLASS_HIGH) => GpuPriority::High,
        _ => GpuPriority::Normal,
    }
}

pub(crate) struct Gpu {
    pub device: ID3D11Device,
    pub context: ID3D11DeviceContext,
    pub manager: IMFDXGIDeviceManager,
    pub winrt: IDirect3DDevice,
    pub luid: LUID,
    pub adapter: String,
}

impl Gpu {
    /// A device on the high-performance GPU, safe to use from several threads.
    pub fn new() -> Result<Self> {
        // SAFETY: Plain D3D11/DXGI/MF object creation; every out pointer is valid.
        unsafe {
            let factory: IDXGIFactory6 = CreateDXGIFactory1().context("Creating the DXGI factory")?;
            let adapter: IDXGIAdapter1 = factory
                .EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE)
                .context("Finding a GPU")?;
            let desc = adapter.GetDesc1().context("Reading the GPU name")?;
            let name_len = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
            let adapter_name = String::from_utf16_lossy(&desc.Description[..name_len]);

            let (mut device, mut context) = (None, None);
            D3D11CreateDevice(
                &adapter,
                D3D_DRIVER_TYPE_UNKNOWN,
                HMODULE::default(),
                D3D11_CREATE_DEVICE_BGRA_SUPPORT | D3D11_CREATE_DEVICE_VIDEO_SUPPORT,
                Some(&[D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0]),
                D3D11_SDK_VERSION,
                Some(&mut device),
                None,
                Some(&mut context),
            )
            .context("Creating the D3D11 device")?;
            let device = device.ok_or(Error::Unsupported("D3D11 returned no device".into()))?;
            let context = context.ok_or(Error::Unsupported("D3D11 returned no context".into()))?;
            // Capture callbacks, the frame pacer and the encoder share the immediate context.
            let _ = device.cast::<ID3D11Multithread>()?.SetMultithreadProtected(true);

            let dxgi: IDXGIDevice = device.cast()?;
            // Keeps capture and encoding responsive while a game saturates the GPU.
            // Values above 0 need a privilege, so this may be ignored.
            let _ = dxgi.SetGPUThreadPriority(7);

            let (mut token, mut manager) = (0, None);
            MFCreateDXGIDeviceManager(&mut token, &mut manager).context("Creating the DXGI device manager")?;
            let manager = manager.ok_or(Error::Unsupported("no DXGI device manager".into()))?;
            manager.ResetDevice(&device, token).context("Sharing the device with Media Foundation")?;

            let winrt = CreateDirect3D11DeviceFromDXGIDevice(&dxgi)
                .context("Wrapping the device for capture")?
                .cast::<IDirect3DDevice>()?;

            Ok(Self { device, context, manager, winrt, luid: desc.AdapterLuid, adapter: adapter_name })
        }
    }
}
