use ort::{
    operator::*,
    value::{TensorElementType, TensorValueType as Tensor, ValueType},
};
#[link(name = "cufft64_11", kind = "raw-dylib")]
extern "C" {
    fn cufftPlan1d(p: *mut i32, n: i32, t: i32, b: i32) -> i32;
    fn cufftSetStream(p: i32, s: *mut std::ffi::c_void) -> i32;
    fn cufftExecR2C(p: i32, x: *mut f32, y: *mut f32) -> i32;
    fn cufftExecC2C(p: i32, x: *mut f32, y: *mut f32, d: i32) -> i32;
    fn cufftDestroy(p: i32) -> i32;
}
pub struct Fft(pub bool);
struct Plan(bool, i32);
fn shape(inv: bool) -> [i64; 4] {
    if inv {
        [4, 336, 4096, 2]
    } else {
        [2, 336, 2049, 2]
    }
}
impl Operator for Fft {
    fn name(&self) -> &str {
        if self.0 {
            "InverseFFT"
        } else {
            "ForwardFFT"
        }
    }
    fn execution_provider_type(&self) -> Option<&str> {
        Some("CUDAExecutionProvider")
    }
    fn inputs(&self) -> Vec<OperatorInput> {
        vec![OperatorInput::required(TensorElementType::Float32)]
    }
    fn outputs(&self) -> Vec<OperatorOutput> {
        vec![OperatorOutput::required(TensorElementType::Float32)]
    }
    fn infer_shape(&self, c: &mut ShapeInferenceContext) -> ort::Result<()> {
        c.set_output(
            0,
            &ValueType::Tensor {
                ty: TensorElementType::Float32,
                shape: shape(self.0).into(),
                dimension_symbols: ort::value::SymbolicDimensions::new(vec![String::new(); 4]),
            },
        )
    }
    fn create_kernel(&self, _: &KernelAttributes) -> ort::Result<Box<dyn Kernel>> {
        Ok(Box::new(Plan(self.0, 0)))
    }
}
fn ck(i: i32) -> ort::Result<()> {
    if i == 0 {
        Ok(())
    } else {
        Err(ort::Error::new(format!("cuFFT error {i}")))
    }
}
impl Drop for Plan {
    fn drop(&mut self) {
        if self.1 != 0 {
            unsafe {
                cufftDestroy(self.1);
            }
        }
    }
}
impl Kernel for Plan {
    fn compute(&mut self, c: &KernelContext) -> ort::Result<()> {
        let a = c.input(0)?.ok_or_else(|| ort::Error::new("input"))?;
        let x = a.downcast_ref::<Tensor<f32>>()?;
        let mut b = c
            .output(0, shape(self.0))?
            .ok_or_else(|| ort::Error::new("output"))?;
        let mut y = b.downcast_mut::<Tensor<f32>>()?;
        let expected = if self.0 {
            shape(true)
        } else {
            [2, 336, 4096, 1]
        };
        if x.shape()[..] != expected
            || x.memory_info().is_cpu_accessible()
            || y.memory_info().is_cpu_accessible()
        {
            return Err(ort::Error::new(format!(
                "invalid device/shape {:?}",
                x.shape()
            )));
        }
        let stream = c
            .compute_stream()?
            .map_or(std::ptr::null_mut(), |p| p.as_ptr());
        // Fixed device 0, serialized session, contiguous FP32 tensors owned by ORT.
        unsafe {
            if self.1 == 0 {
                let mut p = 0;
                ck(cufftPlan1d(
                    &mut p,
                    4096,
                    if self.0 { 0x29 } else { 0x2a },
                    expected[0] as i32 * 336,
                ))?;
                self.1 = p;
            }
            ck(cufftSetStream(self.1, stream))?;
            let i = x.data_ptr() as *mut f32;
            let o = y.data_ptr_mut() as *mut f32;
            ck(if self.0 {
                cufftExecC2C(self.1, i, o, 1)
            } else {
                cufftExecR2C(self.1, i, o)
            })
        }
    }
}
