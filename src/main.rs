mod fft;
mod ring;
use ort::{ep, ep::ArbitrarilyConfigurableExecutionProvider, session::Session, value::TensorRef};
use std::{env, fs, path::Path, time::Instant};
const N: usize = 343980;
const H: usize = 257985;
type Res<T> = Result<T, Box<dyn std::error::Error>>;
fn read(path: &str) -> Res<Vec<f32>> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    let n = reader.duration() as usize;
    if spec.channels != 2
        || spec.sample_rate != 44100
        || spec.sample_format != hound::SampleFormat::Float
        || spec.bits_per_sample != 32
        || n == 0
        || n > 44100 * 600
    {
        return Err("expected nonempty stereo float32 44100 Hz WAV up to ten minutes".into());
    }
    let mut x = vec![0.; 2 * n];
    let mut it = reader.samples::<f32>();
    for i in 0..n {
        for c in 0..2 {
            x[c * n + i] = it.next().ok_or("short WAV")??;
        }
    }
    if !x.iter().all(|v| v.is_finite()) {
        return Err("nonfinite input".into());
    }
    Ok(x)
}
fn save(dir: &Path, i: usize, y: Vec<f32>) -> Res<()> {
    if !y.iter().all(|v| v.is_finite()) {
        return Err("nonfinite prediction".into());
    }
    for (k, name) in ["vocals", "instrumental"].iter().enumerate() {
        let f = fs::File::create_new(dir.join(format!("{i:03}-{name}.wav")))?;
        let mut w = hound::WavWriter::new(
            std::io::BufWriter::new(f),
            hound::WavSpec {
                channels: 2,
                sample_rate: 44100,
                bits_per_sample: 32,
                sample_format: hound::SampleFormat::Float,
            },
        )?;
        for frame in y.as_chunks::<4>().0 {
            w.write_sample(frame[2 * k])?;
            w.write_sample(frame[2 * k + 1])?;
        }
        w.finalize()?;
    }
    Ok(())
}
fn main() -> Res<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let usage = "htdemucs-turbo OUTPUT_DIR INPUT.wav [MORE.wav ...]";
    if args == ["--help"] {
        println!("{usage}");
        return Ok(());
    }
    if args.len() < 2 {
        return Err(usage.into());
    }
    let output = args[0].clone();
    let dir = Path::new(&output);
    if dir.try_exists()? {
        return Err("choose a new output folder".into());
    }
    for p in &args[1..] {
        if !Path::new(p).is_file() {
            return Err(format!("missing input: {p}").into());
        }
    }
    let dll = env::var_os("ORT_DYLIB_PATH").ok_or("set ORT_DYLIB_PATH")?;
    if !Path::new(&dll).is_absolute() || !Path::new(&dll).is_file() {
        return Err("invalid DLL path".into());
    }
    let model = "models/downfft.onnx";
    if !Path::new(model).is_file() {
        return Err("run python setup.py first".into());
    }
    fs::create_dir_all("target/trt")?;
    let t = Instant::now();
    let mut s = Session::builder()?
        .with_memory_pattern(false)?
        .with_parallel_execution(false)?
        .with_config_entry("session.disable_cpu_ep_fallback", "1")?
        .with_operators(
            ort::operator::OperatorDomain::new("turbo")?
                .add(fft::Fft(false))?
                .add(fft::Fft(true))?,
        )?
        .with_execution_providers([
            ep::TensorRT::default()
                .with_engine_cache(true)
                .with_engine_cache_path("target/trt")
                .with_fp16(false)
                .with_arbitrary_config(
                    "trt_op_types_to_exclude",
                    "ForwardFFT,InverseFFT,MultiHeadAttention",
                )
                .build()
                .error_on_failure(),
            ep::CUDA::default().build().error_on_failure(),
        ])?
        .commit_from_file(model)?;
    println!("load {:?}", t.elapsed());
    let input = vec![0f32; N * 2];
    let warm = TensorRef::from_array_view(([1usize, 2, N], input.as_slice()))?;
    drop(s.run(ort::inputs!["mix"=>warm])?);
    let mut r = ring::Ring::new()?;
    fs::create_dir(dir)?;
    let start = Instant::now();
    std::thread::scope(|scope| -> Res<()> {
        let (tx, rx) = std::sync::mpsc::sync_channel(0);
        let (send, recv) = std::sync::mpsc::sync_channel(0);
        scope.spawn(move || {
            for p in &args[1..] {
                if tx.send(read(p).map_err(|e| e.to_string())).is_err() {
                    break;
                }
            }
        });
        let writer = scope.spawn(move || -> Result<(), String> {
            for (i, y) in recv {
                save(dir, i, y).map_err(|e| e.to_string())?
            }
            Ok(())
        });
        for (i, x) in rx.into_iter().enumerate() {
            let x = x?;
            let y = r.run(&mut s, &x, x.len() / 2)?;
            if send.send((i + 1, y)).is_err() {
                break;
            }
        }
        drop(send);
        writer.join().map_err(|_| "writer failed")??;
        Ok(())
    })?;
    println!("batch including WAV I/O {:?}", start.elapsed());
    Ok(())
}
