//! Load-time decoding of GGUF tensors to fp32 (SPEC §8.1: the engine dequantises at load and
//! runs float kernels; Q8_0 is `d · q` with an f16 scale per block of 32).

use poucet_gguf::{dequantize, GgmlType, Gguf};

/// Error of a tensor load.
#[derive(Debug)]
pub enum LoadError {
    Missing(String),
    Shape {
        name: String,
        want: Vec<usize>,
        got: Vec<usize>,
    },
    Type(String),
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LoadError::Missing(n) => write!(f, "missing tensor {n}"),
            LoadError::Shape { name, want, got } => {
                write!(f, "tensor {name}: shape {got:?}, expected {want:?}")
            }
            LoadError::Type(m) => write!(f, "{m}"),
        }
    }
}

impl std::error::Error for LoadError {}

/// Tensor types the engine decodes.
pub fn supported(t: GgmlType) -> bool {
    matches!(
        t,
        GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 | GgmlType::Q8_0 | GgmlType::Q4_0
    )
}

/// Decode tensor `name` to f32 and check its PyTorch shape.
pub fn load_f32(g: &Gguf<'_>, name: &str, shape: &[usize]) -> Result<Vec<f32>, LoadError> {
    let info = g
        .tensor(name)
        .ok_or_else(|| LoadError::Missing(name.to_string()))?;
    if info.shape() != shape {
        return Err(LoadError::Shape {
            name: name.to_string(),
            want: shape.to_vec(),
            got: info.shape(),
        });
    }
    if !supported(info.dtype) {
        return Err(LoadError::Type(format!(
            "tensor {name}: type {} is not supported",
            info.dtype.name()
        )));
    }
    dequantize(info.dtype, g.tensor_bytes(info)).map_err(|e| LoadError::Type(e.to_string()))
}
