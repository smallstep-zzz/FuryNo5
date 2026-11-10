#![feature(proc_macro_hygiene)]
#![feature(register_tool)]
#![register_tool(furiosa_opt)]
use furiosa_opt_std::prelude::*;

axes![A = 2048];
pub type Chip = m![1];
pub type Cluster = m![1 # 2];
pub type Slice = m![A / 8 # 256];
type Register = VrfTensor<f32, Chip, Cluster, Slice, m![A % 8]>;
type Stream = VeTensorShape<Chip, Cluster, Slice, m![A % 8 / 4], m![A % 4]>;

fn ternary_operand<Op: IntoTernaryOperand<f32, Stream>>(_operand: Op) {}

pub fn two_dynamic_trait(register: &Register) {
    ternary_operand((register, -1.0f32));
}

// Expected compile failure: the public API requires scalar f32 operand1.
#[cfg(feature = "three-dynamic-trait")]
pub fn three_dynamic_trait(left: &Register, right: &Register) {
    ternary_operand((left, right));
}

#[device(chip = 1)]
pub fn fma_two_dynamic(
    device: &mut Device,
    left: &HbmTensor<f32, Chip, m![A]>,
    right: &HbmTensor<f32, Chip, m![A]>,
) -> HbmTensor<f32, Chip, m![A]> {
    let left_dm = left.to_dm::<Cluster, Slice, m![A % 8]>(&mut device.tdma);
    let right_dm = right.to_dm::<Cluster, Slice, m![A % 8]>(&mut device.tdma);
    let right_vrf = device.sub.begin(right_dm.view())
        .fetch::<m![1], m![A % 8]>()
        .collect::<m![1], m![A % 8]>()
        .to_vrf::<m![A % 8]>();
    let result = device.main.begin(left_dm.view())
        .fetch::<m![1], m![A % 8]>()
        .collect::<m![1], m![A % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![A % 8 / 4], m![A % 4]>()
        .vector_fp_ternary(FpTernaryOp::FmaF, (&right_vrf, -1.0f32))
        .vector_widen_concat::<m![1], m![A % 8]>()
        .vector_final()
        .commit_trim::<m![A % 8]>()
        .commit::<m![A % 8]>();
    result.to_hbm(&mut device.tdma)
}
