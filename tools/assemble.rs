use std::{env, fs, io::Write};
fn index(mode: usize, j: usize, r: usize, c: usize) -> usize {
    match mode {
        0 => j,
        1 => j % c * r + j / c,
        2 => (j / 2 % c) * r * 2 + j / (8 * c) * 8 + j / (2 * c) % 4 + 4 * (1 - j % 2),
        3 => j / 4,
        _ => panic!("unknown layout"),
    }
}
fn widen(v: u16) -> f32 {
    let e = (v >> 10) & 31;
    assert!(e < 31);
    let m = if e == 0 {
        (v & 1023) as f32 * 2f32.powi(-24)
    } else {
        f32::from_bits(((e as u32 + 112) << 23) | (((v & 1023) as u32) << 13))
    };
    if v >= 32768 {
        -m
    } else {
        m
    }
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::path::PathBuf::from(env::args_os().nth(1).ok_or("missing staging folder")?);
    let src = fs::read(dir.join("stock.th"))?;
    let mut graph = fs::read(dir.join("blank"))?;
    let rows = include_str!("../models/layout.tsv");
    assert_eq!(rows.lines().count(), 549);
    for line in rows.lines() {
        let [dst, p, n, ty, mode, r, c]: [usize; 7] = line
            .split_whitespace()
            .map(str::parse)
            .collect::<Result<Vec<_>, _>>()?
            .try_into()
            .map_err(|_| "invalid row")?;
        let width = match ty {
            10 => 2,
            1 => 4,
            _ => return Err("invalid dtype".into()),
        };
        let slot = &mut graph[dst..dst + n * width];
        assert!(slot.iter().all(|&v| v == 0));
        for (j, x) in slot.chunks_exact_mut(width).enumerate() {
            let k = p + 2 * index(mode, j, r, c);
            let h = &src[k..k + 2];
            if ty == 10 {
                x.copy_from_slice(h)
            } else {
                x.copy_from_slice(&widen(u16::from_le_bytes(h.try_into()?)).to_le_bytes())
            }
        }
    }
    fs::File::create_new(dir.join("ready"))?.write_all(&graph)?;
    Ok(())
}
#[test]
fn layout() {
    assert_eq!(widen(0x3c00), 1.);
    assert_eq!(widen(0x8001), -2f32.powi(-24));
    assert_eq!(index(1, 1, 3, 2), 3);
    assert_eq!(index(2, 0, 4, 1), 4);
    assert_eq!(index(2, 7, 4, 1), 3);
    assert_eq!(index(3, 7, 4, 1), 1);
}
