//! Trusted FuryNo5vISA host runtime template. The generator fills only checked
//! tensor sizes, stable identifiers, and the static dependency schedule.
use eyre::{Context, Result, bail, ensure};
use furiosa_opt_rt::registry::{Entry, entries};
use furiosa_opt_std::prelude::*;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;
use tracing_subscriber::fmt::format::FmtSpan;

type Buffers = BTreeMap<&'static str, HbmBuffer>;
type HostInputs = Vec<(&'static str, Vec<u8>)>;
type Bounds = BTreeMap<&'static str, f64>;
const INPUTS: &[(&str, &str, usize, bool)] = &[@INPUTS@];
const OFFSETS: &[(&str, &str, usize, i64, i64, bool)] = &[@OFFSETS@];
const OUTPUTS: &[(&str, &str)] = &[@OUTPUTS@];
const KERNELS: &[(&str, &str, &str)] = &[
@REGISTRY@
];
const REQUEST_MAX_BYTES: usize = 64 * 1024;

fn parse_options(required: &[&str], optional: &[&str]) -> Result<BTreeMap<String, PathBuf>> {
    let mut args = std::env::args_os().skip(2);
    let mut options = BTreeMap::new();
    while let Some(name) = args.next() {
        let name = name.into_string().map_err(|_| eyre::eyre!("invalid option name"))?;
        ensure!(required.contains(&name.as_str()) || optional.contains(&name.as_str()), "unknown option {name}");
        let value = args.next().ok_or_else(|| eyre::eyre!("missing value for {name}"))?;
        ensure!(options.insert(name.clone(), PathBuf::from(value)).is_none(), "duplicate {name}");
    }
    ensure!(required.iter().all(|key| options.contains_key(*key)), "missing required options");
    Ok(options)
}

fn checked_entries() -> Result<Vec<&'static Entry>> {
    let linked = entries();
    ensure!(linked.len() == KERNELS.len(), "expected all compiler-linked graph kernel entries");
    KERNELS.iter().map(|(_, path, _)| {
        let entry = linked.iter().find(|entry| entry.path() == *path && entry.key().is_empty())
            .ok_or_else(|| eyre::eyre!("missing linked kernel {path}"))?;
        ensure!(!entry.image().is_empty(), "empty compiler image for {path}");
        Ok(entry)
    }).collect()
}

fn write_new(path: &Path, content: &[u8]) -> Result<()> {
    OpenOptions::new().write(true).create_new(true).open(path)?.write_all(content)?;
    Ok(())
}

fn extract_registry(output: &Path) -> Result<Value> {
    let linked = checked_entries()?;
    fs::create_dir_all(output)?;
    let mut rows = Vec::new();
    for ((step, path, image), entry) in KERNELS.iter().zip(linked) {
        write_new(&output.join(image), entry.image())?;
        rows.push(json!({
            "step": step, "entry": path, "key": entry.key(), "image": image,
            "image_format": "furiosa-opt-image-v0.10.0",
        }));
    }
    let value = json!({"schema":"furyno5.visa-graph-registry.v1", "entries":rows});
    write_new(&output.join("registry.json"), &serde_json::to_vec_pretty(&value)?)?;
    Ok(value)
}

fn check_bound(bounds: &mut Bounds, a: &str, b: &str, c: &'static str, k: u32) -> Result<()> {
    let raw = bounds[a] * bounds[b] * f64::from(k);
    let bf16_max = f64::from(f32::from_bits(0x7f7f0000));
    ensure!(raw <= bf16_max / 2.0, "GEMM {c} exceeds the finite BF16 reduction bound");
    // Allow for accumulated FP32 rounding, a BF16 rounding step, and subnormals.
    bounds.insert(c, raw * 1.01 + 1e-38);
    Ok(())
}

fn prepare_offsets(
    inputs: &mut HostInputs, name: &str, output: &'static str,
    index_width: usize, rows: i64, row_bytes: i64,
) -> Result<()> {
    let source = inputs.iter().find(|(key, _)| *key == name)
        .ok_or_else(|| eyre::eyre!("missing embedding indices {name}"))?;
    let mut offsets = Vec::with_capacity(source.1.len() / index_width * 4);
    for word in source.1.chunks_exact(index_width) {
        let index = if index_width == 4 {
            i64::from(i32::from_le_bytes(word.try_into()?))
        } else {
            i64::from_le_bytes(word.try_into()?)
        };
        ensure!(index >= 0 && index < rows, "embedding index outside {name}'s table");
        offsets.extend_from_slice(&i32::try_from(index * row_bytes)?.to_le_bytes());
    }
    inputs.push((output, offsets));
    Ok(())
}

fn read_inputs(input_dir: &Path, constants_only: Option<bool>) -> Result<(HostInputs, Bounds)> {
    let mut input = Vec::with_capacity(INPUTS.len());
    let mut bounds = BTreeMap::new();
    let include = |constant| constants_only.is_none_or(|selection| constant == selection);
    for &(name, dtype, expected, constant) in INPUTS {
        if !include(constant) {
            continue;
        }
        let path = input_dir.join(format!("{name}.{dtype}"));
        let metadata = path.metadata().wrap_err_with(|| format!("checking {}", path.display()))?;
        ensure!(metadata.is_file(), "expected a regular {dtype} file for {name}");
        let file = File::open(&path).wrap_err_with(|| format!("opening {}", path.display()))?;
        ensure!(file.metadata()?.is_file(), "expected a regular {dtype} file for {name}");
        let mut bytes = Vec::with_capacity(expected);
        file.take((expected + 1) as u64).read_to_end(&mut bytes)?;
        ensure!(bytes.len() == expected, "expected exactly {expected} {dtype} bytes for {name}");
        let mut bound = 0.0f64;
        if dtype == "bf16" || dtype == "fp32" {
            for word in bytes.chunks_exact(if dtype == "bf16" { 2 } else { 4 }) {
                let value = if dtype == "bf16" {
                    f32::from_bits(u32::from(u16::from_le_bytes(word.try_into()?)) << 16)
                } else {
                    f32::from_le_bytes(word.try_into()?)
                };
                ensure!(value.is_finite(), "input {name} contains non-finite {dtype}");
                bound = bound.max(f64::from(value).abs());
            }
            bounds.insert(name, bound);
        }
        ensure!(dtype != "bool" || bytes.iter().all(|byte| *byte < 2),
                "input {name} contains an invalid Boolean byte");
        input.push((name, bytes));
    }
    for &(name, output, width, rows, row_bytes, constant) in OFFSETS {
        if include(constant) {
            prepare_offsets(&mut input, name, output, width, rows, row_bytes)?;
        }
    }
    Ok((input, bounds))
}

fn validate_bounds(mut bounds: Bounds) -> Result<()> {
@BOUNDS@
    Ok(())
}

fn read_all_inputs(input_dir: &Path) -> Result<HostInputs> {
    let (input, bounds) = read_inputs(input_dir, None)?;
    validate_bounds(bounds)?;
    Ok(input)
}

async fn upload(device: &mut Device, inputs: HostInputs) -> Result<Buffers> {
    let mut resident = Buffers::new();
    for (name, bytes) in inputs {
        let buffer = HostBuffer::from_vec(bytes).to_hbm(&mut device.pdma).await?;
        resident.insert(name, buffer);
    }
    Ok(resident)
}

fn value<'a>(live: &'a Buffers, resident: &'a Buffers, name: &str) -> Result<&'a HbmBuffer> {
    live.get(name).or_else(|| resident.get(name)).ok_or_else(|| eyre::eyre!("missing graph value {name}"))
}

async fn run_graph(device: &mut Device, resident: &Buffers) -> Result<Buffers> {
    let mut live = Buffers::new();
@LAUNCHES@
    let mut result = Buffers::new();
    for &(name, _) in OUTPUTS {
        let output = if let Some(buffer) = live.remove(name) {
            buffer
        } else {
            value(&live, resident, name)?.alias(..)?
        };
        result.insert(name, output);
    }
    Ok(result)
}

async fn complete_request(device: &mut Device, resident: &Buffers, output_dir: &Path, cpu: bool) -> Result<Value> {
    let started = Instant::now();
    let outputs = run_graph(device, resident).await?;
    let launch_us = started.elapsed().as_secs_f64() * 1e6;
    for &(name, dtype) in OUTPUTS {
        let bytes = outputs[name].to_host(&mut device.pdma).await?;
        write_new(&output_dir.join(format!("{name}.{dtype}")), &bytes)?;
    }
    Ok(json!({
        "backend":if cpu { "plain_cargo_cpu" } else { "furiosa-opt-rt" },
        "completed":true, "kernels":KERNELS.len(), "intermediate_host_transfers":0,
        "resident_launch_us":launch_us, "outputs":OUTPUTS.iter().map(|(name, _)| name).collect::<Vec<_>>(),
    }))
}

fn prepare_request(line: &[u8], constant_bounds: &Bounds) -> Result<(HostInputs, PathBuf)> {
    let request: Value = serde_json::from_slice(line)?;
    let fields = request.as_object().ok_or_else(|| eyre::eyre!("expected a JSON request object"))?;
    ensure!(fields.len() == 2, "expected exactly input_dir and output_dir");
    let request_path = |name: &str| -> Result<&Path> {
        let path = fields.get(name).and_then(Value::as_str).map(Path::new)
            .ok_or_else(|| eyre::eyre!("expected a string for {name}"))?;
        ensure!(path.is_absolute(), "expected an absolute path for {name}");
        Ok(path)
    };
    let input_dir = request_path("input_dir")?;
    let output_dir = request_path("output_dir")?;
    let (input, request_bounds) = read_inputs(input_dir, Some(false))?;
    let mut bounds = constant_bounds.clone();
    bounds.extend(request_bounds);
    validate_bounds(bounds)?;
    fs::create_dir_all(output_dir)?;
    for &(name, dtype) in OUTPUTS {
        let path = output_dir.join(format!("{name}.{dtype}"));
        match path.symlink_metadata() {
            Err(error) if error.kind() == io::ErrorKind::NotFound => (),
            Err(error) => return Err(error.into()),
            Ok(_) => bail!("output file already exists: {}", path.display()),
        }
    }
    Ok((input, output_dir.to_owned()))
}

fn send_message(output: &mut impl Write, message: Value) -> Result<()> {
    serde_json::to_writer(&mut *output, &message)?;
    output.write_all(b"\n")?;
    output.flush()?;
    Ok(())
}

async fn serve(weights_dir: &Path) -> Result<()> {
    checked_entries()?;
    let (constants, constant_bounds) = read_inputs(weights_dir, Some(true))?;
    let mut device = open_device()?;
    let mut resident = upload(&mut device, constants).await?;
    let mut input_stream = io::stdin().lock();
    let mut output_stream = io::stdout().lock();
    send_message(&mut output_stream, json!({"ready":true}))?;
    let mut line = Vec::new();
    loop {
        line.clear();
        let size = (&mut input_stream).take((REQUEST_MAX_BYTES + 1) as u64).read_until(b'\n', &mut line)?;
        if size == 0 {
            return Ok(());
        }
        ensure!(size <= REQUEST_MAX_BYTES && line.last() == Some(&b'\n'), "invalid request framing");
        match prepare_request(&line, &constant_bounds) {
            Ok((input, output_dir)) => {
                let request_names: Vec<_> = input.iter().map(|(name, _)| *name).collect();
                resident.extend(upload(&mut device, input).await?);
                let result = complete_request(&mut device, &resident, &output_dir, false).await?;
                for name in request_names {
                    resident.remove(name);
                }
                send_message(&mut output_stream, result)?;
            }
            Err(error) => send_message(&mut output_stream, json!({"request_error":format!("{error:#}")}))?,
        }
    }
}

fn enable_profile(path: &Path) -> Result<()> {
    ensure!(std::env::var_os("FURIOSA_OPT_PROFILE").is_some(), "set FURIOSA_OPT_PROFILE=info to use the official profiler");
    let writer = std::sync::Mutex::new(OpenOptions::new().write(true).create_new(true).open(path)?);
    tracing_subscriber::fmt().json().with_span_events(FmtSpan::NEW).with_writer(writer).try_init()
        .map_err(|error| eyre::eyre!("could not install the profiler subscriber: {error}"))
}

fn open_device() -> Result<Device> {
    Ok(Device::new(Topology { chips: 1, pes: 8 })?)
}

#[tokio::main]
async fn main() -> Result<()> {
    let action = std::env::args().nth(1);
    match action.as_deref() {
        Some("inspect") => {
            let args = parse_options(&["--output-dir"], &[])?;
            println!("{}", extract_registry(&args["--output-dir"])?);
        }
        Some("serve") => {
            let args = parse_options(&["--weights-dir"], &[])?;
            serve(&args["--weights-dir"]).await?;
        }
        Some("run" | "run-cpu-reference") => {
            let args = parse_options(&["--input-dir", "--output-dir"], &["--profile"])?;
            let cpu = action.as_deref() == Some("run-cpu-reference");
            if cpu {
                ensure!(entries().is_empty() && !args.contains_key("--profile"),
                        "CPU reference requires an unlinked host build");
            } else {
                checked_entries()?;
                if let Some(profile) = args.get("--profile") {
                    enable_profile(profile)?;
                }
            }
            let inputs = read_all_inputs(&args["--input-dir"])?;
            let mut device = open_device()?;
            let resident = upload(&mut device, inputs).await?;
            let output_dir = &args["--output-dir"];
            fs::create_dir_all(output_dir)?;
            println!("{}", complete_request(&mut device, &resident, output_dir, cpu).await?);
        }
        Some("bench") => {
            let args = parse_options(&["--input-dir", "--samples"], &[])?;
            let samples: usize = args["--samples"].to_str().ok_or_else(||eyre::eyre!("invalid sample count"))?.parse()?;
            ensure!((10..=10000).contains(&samples), "samples must be in 10..=10000");
            ensure!(std::env::var_os("FURIOSA_OPT_PROFILE").is_none(), "unset FURIOSA_OPT_PROFILE for unprofiled timings");
            checked_entries()?;
            let inputs = read_all_inputs(&args["--input-dir"])?;
            let mut device = open_device()?;
            let resident = upload(&mut device, inputs).await?;
            let started = Instant::now();
            let first = run_graph(&mut device, &resident).await?;
            let first_us = started.elapsed().as_secs_f64() * 1e6;
            drop(first);
            for _ in 0..8 {
                drop(run_graph(&mut device, &resident).await?);
            }
            let mut warm_us = Vec::with_capacity(samples);
            for _ in 0..samples {
                let started = Instant::now();
                let output = run_graph(&mut device, &resident).await?;
                warm_us.push(started.elapsed().as_secs_f64() * 1e6);
                drop(output);
            }
            println!("{}", json!({
                "backend":"furiosa-opt-rt", "completed":true, "kernels":KERNELS.len(),
                "scope":"resident input HBM, awaited whole graph, output HBM, excludes host transfers",
                "first_resident_launch_us":first_us, "warmups_excluded":8, "warm_us":warm_us,
            }));
        }
        _ => bail!("expected inspect, serve, run, run-cpu-reference, or bench"),
    }
    Ok(())
}
