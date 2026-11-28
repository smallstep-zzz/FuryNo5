"""Typed experimental RNGD row gather for embedding frontier probes."""

from dataclasses import dataclass, field
from pathlib import Path

from .io import InputError, file_digest, write_json
from .visa_v2 import TOOLCHAIN, _CARGO, _HOST_CARGO


@dataclass(frozen=True)
class RowGather:
    rows: int
    width: int
    count: int
    dtype: str
    slice_lanes: int = field(init=False)

    def __post_init__(self):
        if type(self.rows) is not int or type(self.width) is not int or type(self.count) is not int:
            raise InputError('Static integer row, width and index dimensions are required')
        if self.dtype not in ('bf16', 'fp32') or self.rows < 1 or not 1 <= self.width <= 1024:
            raise InputError('Expected a dense BF16 or FP32 row table')
        if self.count < 8 or self.count % 8 or self.row_bytes % 256:
            raise InputError('Gather requires eight-way index placement and a 256-byte-aligned row')
        if self.row_bytes * self.rows > 2**31:
            raise InputError('Gather exceeds the signed byte-offset bound')
        for lanes in (8, 16, 32, 64, 128, 256):
            if self.count % lanes == 0 and self.row_bytes * (self.count // lanes) <= 64 * 1024:
                object.__setattr__(self, 'slice_lanes', lanes)
                return
        raise InputError('No supported placement within the per-slice data bound')

    @property
    def row_bytes(self):
        return self.width * (2 if self.dtype == 'bf16' else 4)


_DEVICE = '''#![feature(proc_macro_hygiene, stmt_expr_attributes, register_tool)]
#![register_tool(furiosa_opt)]
use furiosa_opt_std::prelude::*;

axes![V = @ROWS@, E = @WIDTH@, D = @COUNT@];
type Chip = m![1];
type Cluster = m![1 # 2];
type Slice = m![D % @LANES@@PADDING@];

#[device(chip = 1)]
pub fn lookup(
    device: &mut Device,
    table: &HbmTensor<@TYPE@, Chip, m![V, E]>,
    offsets: &HbmTensor<i32, Chip, m![D]>,
) -> HbmTensor<@TYPE@, Chip, m![D, E]> {
    let values: DmTensor<@TYPE@, Chip, Cluster, Slice, m![D / @LANES@, E]> = table
        .gather::<m![V], m![E]>()
        .by_byte_offsets::<m![D]>(offsets)
        .to_dm(&mut device.tdma);
    values.to_hbm(&mut device.tdma)
}
'''

_HOST = '''use eyre::{Result, ensure};
use fury_visa_gather::{V, E, D, lookup};
use furiosa_opt_rt::registry::entries;
use furiosa_opt_std::prelude::*;
use serde_json::json;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::Path;
use tracing_subscriber::fmt::format::FmtSpan;

const ROW_BYTES: usize = @ROW_BYTES@;

fn read_exact(path: &Path, expected: usize) -> Result<Vec<u8>> {
    let file = File::open(path)?;
    ensure!(file.metadata()?.is_file() && file.metadata()?.len() == expected as u64,
            "wrong input size at {}", path.display());
    let mut bytes = Vec::with_capacity(expected);
    file.take((expected + 1) as u64).read_to_end(&mut bytes)?;
    ensure!(bytes.len() == expected, "input changed while reading");
    Ok(bytes)
}

fn read_offsets(path: &Path) -> Result<Vec<i32>> {
    read_exact(path, D::SIZE * 8)?.chunks_exact(8).map(|item| {
        offset(i64::from_le_bytes(item.try_into()?))
    }).collect()
}

fn offset(index: i64) -> Result<i32> {
    ensure!(index >= 0 && index < V::SIZE as i64, "embedding index is outside the table");
    Ok(i32::try_from(index * ROW_BYTES as i64)?)
}

async fn upload_table(device: &mut Device, source: &Path) -> Result<HbmTensor<@TYPE@, m![1], m![V, E]>> {
    let bytes = read_exact(source, V::SIZE * ROW_BYTES)?;
    Ok(HostBuffer::from_vec(bytes).to_hbm(&mut device.pdma).await?.try_into()?)
}

async fn rows(device: &mut Device, table: &HbmTensor<@TYPE@, m![1], m![V, E]>, offsets: Vec<i32>) -> Result<HostBuffer> {
    let indices = HostTensor::<i32, m![D]>::from_vec(offsets).to_hbm(&mut device.pdma).await?;
    let output = device.launch(lookup, (table, &indices)).await?;
    Ok(output.into_buffer().to_host(&mut device.pdma).await?)
}

async fn serve(table: &Path) -> Result<()> {
    let mut device = Device::new(lookup.topology())?;
    let table = upload_table(&mut device, table).await?;
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    let mut request = vec![0u8; D::SIZE * 4];
    output.write_all(b"VISA1\n")?;
    output.flush()?;
    while input.read(&mut request[..1])? != 0 {
        input.read_exact(&mut request[1..])?;
        let indices = request.chunks_exact(4).map(|item| {
            offset(i64::from(i32::from_le_bytes(item.try_into()?)))
        }).collect::<Result<Vec<_>>>();
        match indices {
            Ok(indices) => {
                let result = rows(&mut device, &table, indices).await?;
                output.write_all(&[0])?;
                output.write_all(&result)?;
            }
            Err(_) => output.write_all(&[1])?,
        }
        output.flush()?;
    }
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let serving = args.first().is_some_and(|value| value == "--serve");
    let minimum = if serving { 2 } else { 3 };
    ensure!(args.len() == minimum || args.len() == minimum + 1,
            "expected TABLE IDS_DIR OUTPUT_DIR [PROFILE] or --serve TABLE [PROFILE]");
    let [entry] = entries() else { eyre::bail!("missing official linked lookup image") };
    ensure!(entry.path() == "fury_visa_gather::lookup" && entry.key().is_empty() && !entry.image().is_empty(),
            "unexpected linked lookup image");
    if let Some(profile) = args.get(minimum) {
        ensure!(std::env::var_os("FURIOSA_OPT_PROFILE").is_some(), "enable the official profiler");
        let sink = OpenOptions::new().write(true).create_new(true).open(profile)?;
        tracing_subscriber::fmt().json().with_span_events(FmtSpan::NEW)
            .with_writer(std::sync::Mutex::new(sink)).try_init()
            .map_err(|err| eyre::eyre!("profiler initialization: {err}"))?;
    }
    if serving {
        return serve(Path::new(&args[1])).await;
    }
    let fixture_dir = Path::new(&args[1]);
    let offsets = ["ids-0.bin", "ids-1.bin"].map(|name| read_offsets(&fixture_dir.join(name)));
    let [a, b] = offsets;
    let offsets = [a?, b?];
    let mut device = Device::new(lookup.topology())?;
    let table = upload_table(&mut device, Path::new(&args[0])).await?;
    let output_dir = Path::new(&args[2]);
    fs::create_dir(output_dir)?;
    for (index, offsets) in offsets.into_iter().enumerate() {
        let bytes = rows(&mut device, &table, offsets).await?;
        OpenOptions::new().write(true).create_new(true).open(output_dir.join(format!("rows-{index}.bin")))?
            .write_all(&bytes)?;
    }
    println!("{}", json!({"backend":"furiosa-opt-rt", "completed":true, "fixtures":2, "entry":entry.path()}));
    Ok(())
}
'''


def _render(template, spec):
    rust_type = 'bf16' if spec.dtype == 'bf16' else 'f32'
    lanes = spec.slice_lanes
    tokens = {'ROWS': spec.rows, 'WIDTH': spec.width, 'COUNT': spec.count, 'TYPE': rust_type,
              'ROW_BYTES': spec.row_bytes, 'LANES': lanes, 'PADDING': f', 1 # {256 // lanes}' if lanes < 256 else ''}
    for key, value in tokens.items():
        template = template.replace(f'@{key}@', str(value))
    return template


def emit_device(spec):
    return _render(_DEVICE, spec)


def generate(spec, output):
    """Write isolated, typed official Opt sources from validated geometry."""
    output = Path(output).resolve()
    src = output/'src'
    src.mkdir(parents=True, exist_ok=False)
    (src/'lib.rs').write_text(emit_device(spec))
    (src/'gather.rs').write_text(_render(_HOST, spec))
    cargo = (_CARGO + _HOST_CARGO).replace('fury_visa_gemm', 'fury_visa_gather')
    cargo = cargo.replace('fury-visa-gemm', 'fury-visa-gather').replace('src/gemm.rs', 'src/gather.rs')
    (output/'Cargo.toml').write_text(cargo)
    (output/'rust-toolchain.toml').write_text(f'[toolchain]\nchannel = "{TOOLCHAIN}"\n')
    result = {'schema': 'furyno5.visa-row-gather.v1', 'shape': [spec.rows, spec.width],
              'indices': spec.count, 'dtype': spec.dtype, 'row_bytes': spec.row_bytes, 'active_slices': spec.slice_lanes,
              'device_source_sha256': file_digest(src/'lib.rs'), 'host_source_sha256': file_digest(src/'gather.rs')}
    write_json(output/'contract.json', result)
    return result
