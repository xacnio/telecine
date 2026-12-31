//! Measures how long our own GPU work takes, with D3D11 timestamp queries.
//! Results are read a few frames later so the CPU never waits on the GPU.

use std::collections::VecDeque;

use windows::Win32::Graphics::Direct3D11::{
    ID3D11Device, ID3D11DeviceContext, ID3D11Query, D3D11_ASYNC_GETDATA_DONOTFLUSH,
    D3D11_QUERY_DATA_TIMESTAMP_DISJOINT, D3D11_QUERY_DESC, D3D11_QUERY_TIMESTAMP, D3D11_QUERY_TIMESTAMP_DISJOINT,
};
use windows::core::Interface;

struct Span {
    disjoint: ID3D11Query,
    begin: ID3D11Query,
    end: ID3D11Query,
}

pub(crate) struct GpuTimer {
    free: Vec<Span>,
    pending: VecDeque<Span>,
    /// Total measured GPU time, in nanoseconds, and how many spans it covers.
    pub total_ns: u64,
    pub max_ns: u64,
    pub count: u64,
}

impl GpuTimer {
    pub fn new(device: &ID3D11Device) -> Option<Self> {
        let query = |kind| {
            let desc = D3D11_QUERY_DESC { Query: kind, MiscFlags: 0 };
            let mut query = None;
            unsafe { device.CreateQuery(&desc, Some(&mut query)) }.ok()?;
            query
        };
        let mut free = Vec::new();
        for _ in 0..16 {
            free.push(Span {
                disjoint: query(D3D11_QUERY_TIMESTAMP_DISJOINT)?,
                begin: query(D3D11_QUERY_TIMESTAMP)?,
                end: query(D3D11_QUERY_TIMESTAMP)?,
            });
        }
        Some(Self { free, pending: VecDeque::new(), total_ns: 0, max_ns: 0, count: 0 })
    }

    /// Times the GPU work `work` submits. Skips timing when all queries are in flight.
    pub fn time<T>(&mut self, context: &ID3D11DeviceContext, work: impl FnOnce() -> T) -> T {
        self.collect(context);
        let Some(span) = self.free.pop() else { return work() };
        unsafe {
            context.Begin(&span.disjoint);
            context.End(&span.begin);
        }
        let out = work();
        unsafe {
            context.End(&span.end);
            context.End(&span.disjoint);
        }
        self.pending.push_back(span);
        out
    }

    /// Reads finished spans without stalling.
    pub fn collect(&mut self, context: &ID3D11DeviceContext) {
        while let Some(span) = self.pending.front() {
            let mut disjoint = D3D11_QUERY_DATA_TIMESTAMP_DISJOINT::default();
            let (mut begin, mut end) = (0u64, 0u64);
            let ready = unsafe {
                get(context, &span.disjoint, &mut disjoint) && get(context, &span.begin, &mut begin) && get(context, &span.end, &mut end)
            };
            if !ready {
                break;
            }
            if !disjoint.Disjoint.as_bool() && disjoint.Frequency > 0 && end >= begin {
                let ns = ((end - begin) as u128 * 1_000_000_000 / disjoint.Frequency as u128) as u64;
                self.total_ns += ns;
                self.max_ns = self.max_ns.max(ns);
                self.count += 1;
            }
            let span = self.pending.pop_front().unwrap();
            self.free.push(span);
        }
    }
}

/// True only when the query result is in `out`. The wrapper maps "not ready" (S_FALSE)
/// to success, so the HRESULT is read straight from the vtable.
unsafe fn get<T>(context: &ID3D11DeviceContext, query: &ID3D11Query, out: &mut T) -> bool {
    unsafe {
        let hr = (Interface::vtable(context).GetData)(
            context.as_raw(),
            query.as_raw(),
            out as *mut T as *mut _,
            std::mem::size_of::<T>() as u32,
            D3D11_ASYNC_GETDATA_DONOTFLUSH.0 as u32,
        );
        hr == windows::Win32::Foundation::S_OK
    }
}
