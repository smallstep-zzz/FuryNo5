//! Trusted host runner for FuryNo5's frozen GEMM ABI. The vendor linker writes
//! the registry and native images; the bundle supplies copies for verification.
use eyre::{Result, bail, ensure};
use furiosa_opt_rt::registry::{Entry, entries};
use furiosa_opt_std::prelude::*;
use fury_visa_gemm::{I, J, K, gemm_kernel};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;
use tracing_subscriber::fmt::format::FmtSpan;

const IMAGE_FORMAT: &str = "furiosa-opt-image-v0.10.0";

fn read_exact(path: &Path, len: usize) -> Result<Vec<u8>> {
    use std::io::Read;
    let file = fs::File::open(path)?;
    ensure!(file.metadata()?.is_file(), "expected a regular file: {}", path.display());
    let mut value = Vec::with_capacity(len);
    file.take((len + 1) as u64).read_to_end(&mut value)?;
    ensure!(value.len() == len, "unexpected buffer size: {}", path.display());
    Ok(value)
}

fn read_bf16(path: &Path, elements: usize) -> Result<Vec<bf16>> {
    let value = read_exact(path, elements * 2)?;
    Ok(value.chunks_exact(2).map(|pair| bf16::from_bits(u16::from_le_bytes([pair[0],pair[1]]))).collect())
}

fn registry(entry: &Entry) -> Value {
    json!({"entry": entry.path(), "key": entry.key(), "image_format": IMAGE_FORMAT})
}

fn device_entry() -> Result<&'static Entry> {
    let [entry] = entries() else {
        bail!("expected one linker-written device entry, build using cargo furiosa-opt");
    };
    ensure!(entry.path().ends_with("::gemm_kernel") && entry.key().is_empty(),
        "unexpected device entry: {}", entry.path());
    ensure!(!entry.image().is_empty(), "missing compiler image");
    Ok(entry)
}

fn parse_options(expected: &[&str]) -> Result<BTreeMap<String,PathBuf>> {
    let mut args = std::env::args_os().skip(2);
    let mut options = BTreeMap::new();
    while let Some(name) = args.next() {
        let name = name.into_string().map_err(|_| eyre::eyre!("invalid option name"))?;
        ensure!(expected.contains(&name.as_str()), "unexpected option: {name}");
        let value = args.next().ok_or_else(|| eyre::eyre!("missing value for {name}"))?;
        ensure!(options.insert(name.clone(), PathBuf::from(value)).is_none(), "duplicate {name}");
    }
    ensure!(options.len() == expected.len(), "missing required options");
    Ok(options)
}

fn sample(elements: usize, multiplier: i32, offset: i32, modulo: i32) -> Vec<bf16> {
    (0..elements).map(|index| {
        let centered = ((index as i32 * multiplier + offset) % modulo) - modulo / 2;
        bf16::from_f32(centered as f32 / 32.0)
    }).collect()
}

fn assert_reference(actual: &[bf16], a: &[bf16], b: &[bf16]) -> Result<()> {
    ensure!(actual.len() == I::SIZE * J::SIZE, "unexpected output shape");
    let mut mismatches = 0;
    for (index, (&value, (a_row,b_row))) in actual.iter().zip(a.chunks_exact(K::SIZE)
        .flat_map(|left| b.chunks_exact(K::SIZE).map(move |right| (left,right)))).enumerate() {
        let sum: f32 = a_row.iter().zip(b_row).map(|(&x,&y)| f32::from(x)*f32::from(y)).sum();
        let oracle = bf16::from_f32(sum);
        if value.to_bits() != oracle.to_bits() {
            if mismatches == 0 { eprintln!("first mismatch index={index}: {value:?} != {oracle:?}"); }
            mismatches += 1;
        }
    }
    ensure!(mismatches == 0, "{mismatches} bitwise differences");
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    match std::env::args().nth(1).as_deref() {
        Some("inspect") => {
            let args = parse_options(&["--image","--registry"])?;
            let entry = device_entry()?;
            fs::write(&args["--image"], entry.image())?;
            fs::write(&args["--registry"], serde_json::to_vec_pretty(&registry(entry))?)?;
        }
        Some("run") => {
            let args = parse_options(&["--image","--registry","--entry","--a","--b","--out"])?;
            let entry = device_entry()?;
            ensure!(args["--entry"].to_str() == Some(entry.path()), "entry differs from the compiler registry");
            let expected = registry(entry);
            ensure!(fs::metadata(&args["--registry"])?.len() <= 4096, "registry exceeds 4096 bytes");
            let supplied: Value = serde_json::from_slice(&fs::read(&args["--registry"])?)?;
            ensure!(supplied == expected, "registry differs from the compiler registry");
            ensure!(read_exact(&args["--image"], entry.image().len())? == entry.image(),
                "image differs from the compiler registry");
            let a = read_bf16(&args["--a"], I::SIZE * K::SIZE)?;
            let b = read_bf16(&args["--b"], J::SIZE * K::SIZE)?;
            ensure!(a.iter().chain(&b).all(|&v| f32::from(v).is_finite()), "non-finite operands");
            let mut device = Device::new(gemm_kernel.topology())?;
            let a = HostTensor::<bf16,m![I,K]>::from_vec(a).to_hbm(&mut device.pdma).await?;
            let b = HostTensor::<bf16,m![J,K]>::from_vec(b).to_hbm(&mut device.pdma).await?;
            let output = launch(gemm_kernel, (&mut device,&a,&b)).await?;
            let words: Vec<bf16> = output.to_host::<m![I,J]>(&mut device.pdma).await?.into_vec();
            ensure!(words.len() == I::SIZE * J::SIZE, "unexpected output element count");
            fs::write(&args["--out"], words.into_iter().flat_map(|x|x.to_bits().to_le_bytes()).collect::<Vec<_>>())?;
            println!("{}", json!({"backend":"furiosa-opt-rt","completed":true}));
        }
        Some("check-cpu") => {
            ensure!(std::env::args_os().len() == 2, "unexpected argument");
            let mut device = Device::new(gemm_kernel.topology())?;
            for offset in [3,9] {
                let a = sample(I::SIZE * K::SIZE,17,offset,31);
                let b = sample(J::SIZE * K::SIZE,13,7,29);
                let a_hbm = HostTensor::<bf16,m![I,K]>::from_vec(a.iter().copied()).to_hbm(&mut device.pdma).await?;
                let b_hbm = HostTensor::<bf16,m![J,K]>::from_vec(b.iter().copied()).to_hbm(&mut device.pdma).await?;
                let output = launch(gemm_kernel, (&mut device,&a_hbm,&b_hbm)).await?;
                let words = output.to_host::<m![I,J]>(&mut device.pdma).await?.into_vec();
                assert_reference(&words,&a,&b)?;
            }
            println!("{}", json!({"backend":"plain_cargo_cpu","completed":true,"bitwise":true,"fixtures":2}));
        }
        Some("bench") => {
            let args = parse_options(&["--samples", "--profile"])?;
            let samples: usize = args["--samples"].to_str().ok_or_else(||eyre::eyre!("invalid sample count"))?.parse()?;
            ensure!((10..=10000).contains(&samples), "sample count out of bounds");
            device_entry()?;
            let profiled = args["--profile"] != Path::new("-");
            if profiled {
                ensure!(std::env::var_os("FURIOSA_OPT_PROFILE").is_some(),
                        "set FURIOSA_OPT_PROFILE=info for official profiling");
                // The vendor runtime creates complete device spans without entering
                // them. Capture span creation so cycle fields are not dropped.
                let writer = std::sync::Mutex::new(fs::File::create(&args["--profile"])?);
                tracing_subscriber::fmt().json().with_span_events(FmtSpan::NEW)
                    .with_writer(writer).try_init()
                    .map_err(|error| eyre::eyre!("could not install profiler subscriber: {error}"))?;
            } else {
                ensure!(std::env::var_os("FURIOSA_OPT_PROFILE").is_none(), "unset FURIOSA_OPT_PROFILE for unprofiled timings");
            }
            let mut device = Device::new(gemm_kernel.topology())?;
            let mut first = None;
            let mut sample_us = Vec::with_capacity(samples);
            for (case,offset) in [3,9].into_iter().enumerate() {
                let a = sample(I::SIZE * K::SIZE,17,offset,31);
                let b = sample(J::SIZE * K::SIZE,13,7,29);
                let a_hbm = HostTensor::<bf16,m![I,K]>::from_vec(a.iter().copied()).to_hbm(&mut device.pdma).await?;
                let b_hbm = HostTensor::<bf16,m![J,K]>::from_vec(b.iter().copied()).to_hbm(&mut device.pdma).await?;
                let started = Instant::now();
                let output = launch(gemm_kernel, (&mut device,&a_hbm,&b_hbm)).await?;
                if case == 0 { first = Some(started.elapsed().as_secs_f64()*1e6); }
                let words = output.to_host::<m![I,J]>(&mut device.pdma).await?.into_vec();
                assert_reference(&words,&a,&b)?;
                if case != 0 || profiled { continue; }
                for _ in 0..8 { drop(launch(gemm_kernel, (&mut device,&a_hbm,&b_hbm)).await?); }
                for _ in 0..samples {
                    let started = Instant::now();
                    let output = launch(gemm_kernel, (&mut device,&a_hbm,&b_hbm)).await?;
                    sample_us.push(started.elapsed().as_secs_f64()*1e6);
                    drop(output);
                }
            }
            let mut ordered = sample_us.clone();
            ordered.sort_by(f64::total_cmp);
            let median_us = if samples % 2 == 0 {
                (ordered.get(samples/2-1).copied().unwrap_or_default() + ordered.get(samples/2).copied().unwrap_or_default())/2.0
            } else { ordered.get(samples/2).copied().unwrap_or_default() };
            println!("{}",json!({"backend":"furiosa-opt-rt","completed":true,"bitwise":true,"fixtures":2,
                "profiled":profiled,"first_excluded":true,"warmups_excluded":if profiled { 0 } else { 8 },
                "first_resident_launch_us":first,"sample_count":sample_us.len(),
                "median_us":(!profiled).then_some(median_us),
                "p95_us":ordered.get((samples*95).div_ceil(100)-1), "warm_us":sample_us,
                "scope":"resident input HBM, awaited completion, output HBM, excludes host transfers"}));
        }
        _ => bail!("expected inspect, run, check-cpu, or bench"),
    }
    Ok(())
}
