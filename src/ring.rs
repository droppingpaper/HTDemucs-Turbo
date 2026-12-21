use super::*;
use ort::memory::{AllocationDevice, AllocatorType, MemoryInfo, MemoryType};
use std::ffi::{c_void, CString};
type P = *mut c_void;
#[link(name = "nvcuda", kind = "raw-dylib")]
extern "system" {
    fn cuModuleLoadData(m: *mut P, d: *const u8) -> i32;
    fn cuModuleGetFunction(f: *mut P, m: P, n: *const u8) -> i32;
    fn cuModuleUnload(m: P) -> i32;
    fn cuLaunchKernel(
        f: P,
        x: u32,
        y: u32,
        z: u32,
        a: u32,
        b: u32,
        c: u32,
        sh: u32,
        s: P,
        args: *mut P,
        extra: *mut P,
    ) -> i32;
}
#[link(name = "cudart64_12", kind = "raw-dylib")]
extern "C" {
    fn cudaMalloc(p: *mut P, n: usize) -> i32;
    fn cudaFree(p: P) -> i32;
    fn cudaMallocHost(p: *mut P, n: usize) -> i32;
    fn cudaFreeHost(p: P) -> i32;
    fn cudaStreamCreateWithFlags(s: *mut P, flags: u32) -> i32;
    fn cudaStreamSynchronize(s: P) -> i32;
    fn cudaStreamDestroy(s: P) -> i32;
    fn cudaMemcpyAsync(d: P, x: P, n: usize, k: i32, s: P) -> i32;
    fn cudaEventCreateWithFlags(e: *mut P, flags: u32) -> i32;
    fn cudaEventRecord(e: P, s: P) -> i32;
    fn cudaEventSynchronize(e: P) -> i32;
    fn cudaEventDestroy(e: P) -> i32;
}
// Keep the caller's ORT tensor alive until the independent reader has stopped.
fn finish_read(work: impl FnOnce() -> Res<()>, drain: impl FnOnce() -> i32) -> Res<()> {
    if let Err(err) = work() {
        let status = drain();
        if status != 0 {
            return Err(format!("{err}; CUDA stream synchronization failed: {status}").into());
        }
        return Err(err);
    }
    Ok(())
}

#[test]
fn drain_only_on_failed_read() {
    for failure in 0..=3 {
        let mut drained = false;
        let res = finish_read(
            || (0..3).try_for_each(|step| ok(i32::from(step == failure))),
            || {
                drained = true;
                0
            },
        );
        assert_eq!(drained, failure < 3);
        assert_eq!(res.is_err(), drained);
    }
    assert!(finish_read(|| ok(1), || 2)
        .unwrap_err()
        .to_string()
        .contains("failed: 2"));
}

fn ok(i: i32) -> Res<()> {
    if i == 0 {
        Ok(())
    } else {
        Err(format!("CUDA status {i}").into())
    }
}
// Two hop-sized slots. The previous window's uncommitted tail occupies the first N-H positions of the next slot.
fn kernel() -> CString {
    let mut p = String::from(
        r#".version 7.0
.target sm_80
.address_size 64
.visible .entry ola(.param .u64 inputp,.param .u64 ringp,.param .u64 outp,.param .u32 len,.param .u32 emit,.param .u32 prev,.param .f64 step){
.reg .u32 %r<16>; .reg .u64 %d<12>; .reg .f32 %f<24>; .reg .f64 %a<4>; .reg .pred %p<4>;
mov.u32 %r0,%ctaid.x; mov.u32 %r1,%tid.x; mad.lo.u32 %r2,%r0,256,%r1;
ld.param.u32 %r3,[len];setp.ge.u32 %p0,%r2,%r3; @%p0 ret;
ld.param.u32 %r4,[emit]; ld.param.u32 %r5,[prev];setp.lt.u32 %p1,%r2,%r5;setp.lt.u32 %p2,%r2,%r4;
ld.param.u64 %d0,[inputp];ld.param.u64 %d1,[ringp];ld.param.u64 %d2,[outp];
mul.wide.u32 %d3,%r2,4;add.u64 %d0,%d0,%d3;add.u64 %d1,%d1,%d3;mul.wide.u32 %d4,%r2,16;add.u64 %d2,%d2,%d4;
ld.param.f64 %a0,[step];add.u32 %r6,%r2,1;cvt.rn.f64.u32 %a1,%r6;mul.rn.f64 %a2,%a0,%a1;sub.rn.f64 %a2,%a2,0d3ff0000000000000;cvt.rn.f32.f64 %f0,%a2;abs.f32 %f0,%f0;sub.rn.f32 %f0,0f3f800000,%f0;
mov.f32 %f1,0f00000000;@%p1 ld.global.f32 %f1,[%d1+11007360];add.rn.f32 %f1,%f1,%f0;@!%p2 st.global.f32 [%d1+11007360],%f1;
"#,
    );
    for i in 0..8 {
        let a = i * N * 4;
        let b = i * N * 4;
        let r = i + 4;
        p+=&format!("ld.global.f32 %f2,[%d0+{a}];mul.rn.f32 %f2,%f2,%f0;mov.f32 %f3,0f00000000;@%p1 ld.global.f32 %f3,[%d1+{b}];add.rn.f32 %f2,%f3,%f2;@!%p2 st.global.f32 [%d1+{b}],%f2;@%p2 div.rn.f32 %f{r},%f2,%f1;\n");
    }
    p += r#"@!%p2 ret;add.rn.f32 %f4,%f4,%f6;add.rn.f32 %f4,%f4,%f8;add.rn.f32 %f5,%f5,%f7;add.rn.f32 %f5,%f5,%f9;st.global.v4.f32 [%d2],{%f10,%f11,%f4,%f5};ret;}"#;
    CString::new(p).unwrap()
}
#[derive(Default)]
pub struct Ring {
    m: P,
    f: P,
    s: P,
    e: P,
    r: P,
    d: P,
    h: P,
}
impl Drop for Ring {
    fn drop(&mut self) {
        unsafe {
            if !self.s.is_null() {
                cudaStreamSynchronize(self.s);
                cudaStreamDestroy(self.s);
            }
            if !self.e.is_null() {
                cudaEventDestroy(self.e);
            }
            for v in [self.r, self.d] {
                if !v.is_null() {
                    cudaFree(v);
                }
            }
            if !self.h.is_null() {
                cudaFreeHost(self.h);
            }
            if !self.m.is_null() {
                cuModuleUnload(self.m);
            }
        }
    }
}
impl Ring {
    pub fn new() -> Res<Self> {
        let mut q = Self::default();
        unsafe {
            ok(cudaStreamCreateWithFlags(&mut q.s, 1))?;
            ok(cudaEventCreateWithFlags(&mut q.e, 2))?;
            ok(cudaMalloc(&mut q.r, 9 * N * 4))?;
            ok(cudaMalloc(&mut q.d, 2 * N * 16))?;
            ok(cudaMallocHost(&mut q.h, 2 * N * 16))?;
            ok(cuModuleLoadData(&mut q.m, kernel().as_ptr().cast()))?;
            ok(cuModuleGetFunction(&mut q.f, q.m, c"ola".as_ptr().cast()))?;
        }
        Ok(q)
    }
    pub fn run(&mut self, s: &mut Session, x: &[f32], n: usize) -> Res<Vec<f32>> {
        assert_eq!(x.len(), 2 * n);
        let mem = MemoryInfo::new(
            AllocationDevice::CUDA,
            0,
            AllocatorType::Device,
            MemoryType::Default,
        )?;
        let mut buf = vec![0f32; 2 * N];
        let mut result = Vec::with_capacity(4 * n);
        let mut pending = None;
        let mut previous = 0u32;
        for (k, i) in (0..n).step_by(H).enumerate() {
            let len = N.min(n - i);
            let emit = if i + len == n { len } else { H };
            for c in 0..2 {
                let b = &mut buf[c * N..(c + 1) * N];
                b[..len].copy_from_slice(&x[c * n + i..c * n + i + len]);
                b[len..].fill(0.);
            }
            let mut binding = s.create_binding()?;
            let input = TensorRef::from_array_view(([1usize, 2, N], buf.as_slice()))?;
            binding.bind_input("mix", &input)?;
            binding.bind_output_to_device("stems", &mem)?;
            let out = s.run_binding(&binding)?;
            let t = out["stems"].downcast_ref::<ort::value::TensorValueType<f32>>()?;
            assert_eq!(&t.shape()[..], &[1, 4, 2, N as i64]);
            assert!(!t.memory_info().is_cpu_accessible());
            unsafe {
                let mut a = t.data_ptr();
                let mut b = self.r;
                let off = (k % 2) * N * 16;
                let mut d = self.d.byte_add(off);
                let h = self.h.byte_add(off);
                let mut l = len as u32;
                let mut count = emit as u32;
                let mut step = 2.0f64 / (len + 1) as f64;
                let mut args = [
                    (&mut a as *mut _) as P,
                    (&mut b as *mut _) as P,
                    (&mut d as *mut _) as P,
                    (&mut l as *mut _) as P,
                    (&mut count as *mut _) as P,
                    (&mut previous as *mut _) as P,
                    (&mut step as *mut _) as P,
                ];
                ok(cuLaunchKernel(
                    self.f,
                    len.div_ceil(256) as u32,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    self.s,
                    args.as_mut_ptr(),
                    std::ptr::null_mut(),
                ))?;
                // Event precedes readback. Keep ORT output alive through its last device read.
                finish_read(
                    || {
                        ok(cudaEventRecord(self.e, self.s))?;
                        ok(cudaMemcpyAsync(h, d, emit * 16, 2, self.s))?;
                        ok(cudaEventSynchronize(self.e))
                    },
                    || cudaStreamSynchronize(self.s),
                )?;
                if let Some((ptr, size)) = pending.take() {
                    result.extend_from_slice(std::slice::from_raw_parts(ptr, size));
                }
                pending = Some((h.cast::<f32>(), emit * 4));
                previous = (len - emit) as u32;
                if emit == len {
                    ok(cudaStreamSynchronize(self.s))?;
                    result.extend_from_slice(std::slice::from_raw_parts(h.cast::<f32>(), emit * 4));
                    break;
                }
                // rotate tail to start of accumulation slot via device-only copies
                for j in 0..9 {
                    let dst = self.r.byte_add(j * N * 4);
                    ok(cudaMemcpyAsync(
                        dst,
                        dst.byte_add(H * 4),
                        (N - H) * 4,
                        3,
                        self.s,
                    ))?;
                }
            }
        }
        assert_eq!(result.len(), 4 * n);
        Ok(result)
    }
}
