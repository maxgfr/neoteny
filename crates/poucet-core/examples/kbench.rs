use poucet_core::kernels::matmul;
use std::time::Instant;
fn main() {
    for (rows, k, n) in [
        (1usize, 512usize, 2048usize),
        (1, 2048, 512),
        (1, 512, 8192),
        (32, 512, 2048),
        (1, 128, 2048),
    ] {
        let x: Vec<f32> = (0..rows * k).map(|i| (i % 7) as f32 * 0.1).collect();
        let w: Vec<f32> = (0..n * k).map(|i| (i % 13) as f32 * 0.01).collect();
        let mut y = vec![0.0; rows * n];
        let reps = (200_000_000 / (rows * k * n)).max(3);
        let t = Instant::now();
        for _ in 0..reps {
            matmul(&x, rows, k, &w, n, &mut y);
        }
        let dt = t.elapsed().as_secs_f64() / reps as f64;
        println!(
            "{rows}x{k}x{n}: {:.3} ms, {:.1} GFLOP/s, {:.1} GB/s weights",
            dt * 1e3,
            2.0 * (rows * k * n) as f64 / dt / 1e9,
            (n * k * 4) as f64 / dt / 1e9
        );
    }
}
