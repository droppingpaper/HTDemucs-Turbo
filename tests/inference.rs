use std::{fs, process::Command};
#[test]
#[ignore = "requires setup.py and NVIDIA runtime"]
fn two_windows() -> Result<(), Box<dyn std::error::Error>> {
    let d = std::path::PathBuf::from(format!("target/smoke-{}", std::process::id()));
    fs::create_dir(&d)?;
    let p = d.join("mix.wav");
    let out = d.join("stems");
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: 44100,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut w = hound::WavWriter::create(&p, spec)?;
    let frames = 343981;
    for i in 0..frames {
        w.write_sample(0.15 * (i as f32 * 0.031).sin())?;
        w.write_sample(0.12 * (i as f32 * 0.053).sin())?;
    }
    w.finalize()?;
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_htdemucs-turbo"));
    cmd.arg(&out).arg(&p).arg(&p);
    assert!(cmd.status()?.success());
    assert!(!cmd.output()?.status.success());
    let mut peak = 0f32;
    for name in ["vocals", "instrumental"] {
        let first = out.join(format!("001-{name}.wav"));
        assert_eq!(
            fs::read(&first)?,
            fs::read(out.join(format!("002-{name}.wav")))?
        );
        let mut f = hound::WavReader::open(first)?;
        assert_eq!(f.spec(), spec);
        assert_eq!(f.duration(), frames);
        for v in f.samples::<f32>() {
            let v = v?;
            assert!(v.is_finite());
            peak = peak.max(v.abs());
        }
    }
    assert!(peak > 1e-5);
    fs::remove_dir_all(d)?;
    Ok(())
}
