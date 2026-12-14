# Introduction

This repository contains ONNX/TensorRT version of some models from [Music Source Separation Training repository](https://github.com/ZFTurbo/Music-Source-Separation-Training/).

## Running Models in ONNX/TensorRT

### Running with ONNX

To run a model in ONNX format, use the following parameters:

```bash
python inference.py \
    --model_type htdemucs \
    --config_path path/to/config.yaml \
    --input_folder path/to/input \
    --store_dir path/to/output \
    --use_onnx \
    --onnx_model_path path/to/model.onnx
```

Key parameters:
- `--use_onnx`: Enable the use of an ONNX model
- `--onnx_model_path`: Path to the ONNX model
- `--model_type`: Model type (htdemucs, bs_roformer, mel_band_roformer, etc.)
- `--config_path`: Path to the configuration file
- `--input_folder`: Folder with input audio files
- `--store_dir`: Folder to save the results

### Running with TensorRT

To run a model in TensorRT format, use the following parameters:

```bash
python inference.py \
    --model_type htdemucs \
    --config_path path/to/config.yaml \
    --input_folder path/to/input \
    --store_dir path/to/output \
    --use_tensorrt \
    --tensorrt_model_path path/to/model.engine
```

Key parameters:
- `--use_tensorrt`: Enable the use of a TensorRT model
- `--tensorrt_model_path`: Path to the TensorRT engine file
- `--model_type`: Model type (htdemucs, bs_roformer, mel_band_roformer, etc.)
- `--config_path`: Path to the configuration file
- `--input_folder`: Folder with input audio files
- `--store_dir`: Folder to save the results

# Exporting to ONNX

A module for exporting audio source separation models from PyTorch to ONNX format.

## Description

The `export_to_onnx` module provides functionality for converting audio source separation models from PyTorch format to ONNX. It supports various model types, including:
- HTDemucs
- BS Roformer
- Mel Band Roformer
- SCNet (`scnet`)
- SC-Former (`sc_former`, old name `scnet_roformer`)
- mdx23c
- segm

Only the network itself is exported: STFT / iSTFT run in PyTorch before / after the ONNX or TensorRT model
(see `models/preprocess.py`). For SCNet the `rfft` / `irfft` inside the separation network are replaced with an
exact DFT done with matrix multiplications (`models_without_stft/scnet_no_stft.py`), because TensorRT has no FFT
layer. The same DFT is used for SC-Former (`models_without_stft/sc_former_no_stft.py`); there the rotary
embedding tables are also given as constants, because building them in the graph crashes the TorchScript ONNX
exporter. The exported model has a fixed time length: it is defined by `audio.chunk_size` from the config.

## Usage

### Exporting to ONNX

```python
from export_to_onnx import export_model_to_onnx

export_model_to_onnx(
    config=your_config,
    model=your_model,
    model_type='htdemucs',
    output_path='path/to/output/model.onnx'
)
```

### As a standalone script

```bash
python export_to_onnx.py \
    --model_type htdemucs \
    --config_path path/to/config.yaml \
    --checkpoint_path path/to/checkpoint.pth \
    --output_path path/to/output/model.onnx \
    --opset_version 17 \
    --force_cpu
```

### Command-line parameters

- `--model_type`: Model type (htdemucs, bs_roformer, mel_band_roformer, etc.)
- `--config_path`: Path to the model's configuration file
- `--checkpoint_path`: Path to the model checkpoint
- `--output_path`: Path to save the ONNX model
- `--opset_version`: ONNX opset version (default is 17)
- `--force_cpu`: Force CPU usage even if CUDA is available
- `--fp16`: Export the network in fp16 (optional, best done on GPU). GroupNorm / LayerNorm, rotary embeddings and
  the SCNet / SC-Former DFT stay in fp32, as with torch autocast; model inputs and outputs stay fp32, so inference
  works the same way (see `models_without_stft/fp16.py`). Use it for fp16 TensorRT engines on TensorRT 11 and for
  onnxruntime CUDA. The export check compares onnxruntime with torch by relative L2 error instead of per element.

# Exporting to TensorRT

## Description

The `export_to_tensorrt` module provides functionality for converting audio source separation models from ONNX format to a TensorRT Engine. It supports various model types, including:
- HTDemucs
- BS Roformer
- Mel Band Roformer
- SCNet (`scnet`)
- SC-Former (`sc_former`, old name `scnet_roformer`)
- mdx23c
- segm

## Usage

### Exporting to TensorRT

```python
from export_to_tensorrt import export_to_tensorrt

export_to_tensorrt(
    onnx_path='path/to/model.onnx',
    model_type='htdemucs',
    config=your_config,
    output_path='path/to/output/model.engine',
    fp16=True
)
```

### As a standalone script

```bash
python export_to_tensorrt.py \
    --onnx_path path/to/model.onnx \
    --model_type htdemucs \
    --config_path path/to/config.yaml \
    --output_path path/to/output/model.engine \
    --fp16
```

### Command-line parameters

- `--onnx_path`: Path to the ONNX model
- `--model_type`: Model type (htdemucs, bs_roformer, mel_band_roformer, etc.)
- `--config_path`: Path to the model's configuration file
- `--output_path`: Path to save the TensorRT engine
- `--fp16`: Use FP16 precision (optional). TensorRT 11 builds only strongly typed networks and has no FP16 flag:
  there the engine precision follows the ONNX model, and the flag is ignored. For an fp16 engine on TensorRT 11
  export the ONNX model with `export_to_onnx.py --fp16`.
- `--workspace_gb`: Max builder workspace in GB (optional, default: TensorRT default)
