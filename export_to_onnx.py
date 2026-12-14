import torch
import torch.nn as nn
from typing import Dict, Any, Union
import onnxruntime
import onnx
import numpy as np
import argparse
import os
from utils import get_model_from_config, load_start_checkpoint
from models_without_stft.fp16 import to_half
from models.preprocess import STFT, HTDemucs_processor, BS_roformer_processor, Mel_band_roformer_processor, SCNet_processor, SCFormer_processor
import warnings
warnings.filterwarnings("ignore")

# torch >= 2.9 uses the dynamo exporter by default; these models are exported with the TorchScript exporter
import inspect
EXPORT_KWARGS = {'dynamo': False} if 'dynamo' in inspect.signature(torch.onnx.export).parameters else {}

class ModelExporter:
    def __init__(self, config: Dict[str, Any], model: nn.Module, model_type: str, fp16: bool = False):
        """
        Initialize the model exporter.
        
        Args:
            config: Model configuration dictionary
            model: PyTorch model to export
            model_type: Type of model ('htdemucs', 'bs_roformer', 'mel_band_roformer', etc.)
            fp16: Export the network in fp16 (norms, rotary and DFT stay fp32; inputs / outputs stay fp32)
        """
        self.config = config
        self.model = model
        self.model_type = model_type
        self.fp16 = fp16
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.model.eval()
        if fp16:
            if self.device.type != 'cuda':
                print("Warning: fp16 export on CPU, the check against torch will be slow")
            self.model = to_half(self.model).eval()
        
        if model_type == 'htdemucs':
            self.preprocessor = HTDemucs_processor(config)
        elif model_type == 'bs_roformer':
            self.preprocessor = BS_roformer_processor(**dict(config.model))
        elif model_type == 'mel_band_roformer':
            self.preprocessor = Mel_band_roformer_processor(**dict(config.model))
        elif model_type == 'scnet':
            self.preprocessor = SCNet_processor(config)
        elif model_type in ('sc_former', 'scnet_roformer'):
            self.preprocessor = SCFormer_processor(config)
        else:
            self.preprocessor = STFT(config.audio)

    def _get_input_shape(self) -> tuple:
        """
        Determine input shape based on model type and configuration.
        """
        if self.model_type == 'htdemucs':
            chunk_size = self.config.training.samplerate * self.config.training.segment
            return (1, 2, chunk_size)
        else:
            chunk_size = self.config.audio.chunk_size
            return (1, 2, chunk_size)

    def _create_dummy_input(self) -> torch.Tensor:
        """
        Create dummy input tensor for ONNX export.
        """
        input_shape = self._get_input_shape()
        return torch.randn(input_shape, device=self.device)

    def _preprocess_input(self, x: torch.Tensor) -> torch.Tensor:
        """
        Preprocess input tensor according to model type.
        """
        if self.model_type == 'htdemucs':
            # For HTDemucs, we need both raw audio and STFT representation
            stft_repr = self.preprocessor.stft(x)
            return stft_repr, x
        else:
            # For other models, just return STFT representation
            return self.preprocessor.stft(x)

    def export(self, output_path: str, opset_version: int = 17) -> None:
        """
        Export the model to ONNX format.
        
        Args:
            output_path: Path to save the ONNX model
            opset_version: ONNX opset version to use
        """
        dummy_input = self._create_dummy_input()
        if self.model_type == 'htdemucs':
            if self.config.inference.batch_size > 1:
                stft_repr, raw_audio = self._preprocess_input(dummy_input)
                torch.onnx.export(
                    self.model,
                    (stft_repr, raw_audio),
                    output_path,
                    export_params=True,
                    opset_version=opset_version,
                    do_constant_folding=True,
                    **EXPORT_KWARGS,
                    input_names=['stft_input', 'raw_audio'],
                    output_names=['output_x', 'output_xt'],
                    dynamic_axes={
                        'stft_input': {0: 'batch_size'},
                        'raw_audio': {0: 'batch_size'},
                        'output_x': {0: 'batch_size'},
                        'output_xt': {0: 'batch_size'}
                    }
                )
            else:
                stft_repr, raw_audio = self._preprocess_input(dummy_input)
                torch.onnx.export(
                    self.model,
                    (stft_repr, raw_audio),
                    output_path,
                    export_params=True,
                    opset_version=opset_version,
                    do_constant_folding=True,
                    **EXPORT_KWARGS,
                    input_names=['stft_input', 'raw_audio'],
                    output_names=['output_x', 'output_xt']
                )
        else:
            if self.config.inference.batch_size > 1:
                stft_repr = self._preprocess_input(dummy_input)
                torch.onnx.export(
                    self.model,
                    stft_repr,
                    output_path,
                    export_params=True,
                    opset_version=opset_version,
                    do_constant_folding=True,
                    **EXPORT_KWARGS,
                    input_names=['input'],
                    output_names=['output'],
                    dynamic_axes={
                        'input': {0: 'batch_size'},
                        'output': {0: 'batch_size'}
                    }
                )
            else:
                stft_repr = self._preprocess_input(dummy_input)
                torch.onnx.export(
                    self.model,
                    stft_repr,
                    output_path,
                    export_params=True,
                    opset_version=opset_version,
                    do_constant_folding=True,
                    **EXPORT_KWARGS,
                    input_names=['input'],
                    output_names=['output']
                )
        
        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)
        
        ort_session = onnxruntime.InferenceSession(output_path)
        
        if self.model_type == 'htdemucs':
            ort_inputs = {
                'stft_input': stft_repr.cpu().numpy(),
                'raw_audio': raw_audio.cpu().numpy()
            }
        else:
            ort_inputs = {ort_session.get_inputs()[0].name: stft_repr.cpu().numpy()}
            
        ort_outputs = ort_session.run(None, ort_inputs)
        
        with torch.no_grad():
            if self.model_type == 'htdemucs':
                torch_output = self.model(stft_repr, raw_audio)
            else:
                torch_output = self.model(stft_repr)
        
        if self.model_type == 'htdemucs':
            self._check_output(torch_output[0], ort_outputs[0])
            self._check_output(torch_output[1], ort_outputs[1])
        else:
            self._check_output(torch_output, ort_outputs[0])
        
        print(f"Model successfully exported to {output_path}")

    def _check_output(self, torch_output: torch.Tensor, ort_output: np.ndarray) -> None:
        """
        Compare the onnxruntime (CPU) output with the torch output.
        fp16: a few elements may differ a lot on the random test input (fp16 rounding differs between torch CUDA
        and onnxruntime CPU), so the relative L2 error is checked instead of element-wise closeness.
        """
        torch_output = torch_output.float().cpu().numpy()
        if self.fp16:
            err = np.linalg.norm(torch_output - ort_output) / max(np.linalg.norm(torch_output), 1e-12)
            print(f"Relative L2 error onnxruntime vs torch (fp16): {err:.2e} ({-20 * np.log10(max(err, 1e-12)):.1f} dB)")
            if err > 5e-2:  # catches broken exports, not fp16 rounding (real audio is usually > 45 dB)
                raise AssertionError(f"fp16 ONNX output differs from torch: relative L2 error {err:.2e}")
        else:
            np.testing.assert_allclose(torch_output, ort_output, rtol=5e-1, atol=1e-1)

def export_model_to_onnx(
    config: Dict[str, Any],
    model: nn.Module,
    model_type: str,
    output_path: str,
    opset_version: int = 12,
    fp16: bool = False
) -> None:
    """
    Helper function to export a model to ONNX format.
    
    Args:
        config: Model configuration dictionary
        model: PyTorch model to export
        model_type: Type of model ('htdemucs', 'bs_roformer', 'mel_band_roformer', etc.)
        output_path: Path to save the ONNX model
        opset_version: ONNX opset version to use
        fp16: Export the network in fp16 (needed for fp16 TensorRT >= 11 engines)
    """
    exporter = ModelExporter(config, model, model_type, fp16)
    exporter.export(output_path, opset_version)

def parse_args():
    parser = argparse.ArgumentParser(description='Export PyTorch model to ONNX format')
    parser.add_argument('--model_type', type=str, required=True,
                      help='Type of model (htdemucs, bs_roformer, mel_band_roformer, scnet, etc.)')
    parser.add_argument('--config_path', type=str, required=True,
                      help='Path to model configuration file')
    parser.add_argument('--checkpoint_path', type=str, required=True,
                      help='Path to model checkpoint')
    parser.add_argument('--output_path', type=str, required=True,
                      help='Path to save the ONNX model')
    parser.add_argument('--opset_version', type=int, default=17,
                      help='ONNX opset version to use')
    parser.add_argument('--force_cpu', action='store_true',
                      help='Force CPU usage even if CUDA is available')
    parser.add_argument("--lora_checkpoint", type=str, default='', 
                      help="Initial checkpoint to LoRA weights")
    parser.add_argument('--fp16', action='store_true',
                      help='Export the network in fp16 (GroupNorm / LayerNorm, rotary embeddings and DFT stay fp32, '
                           'inputs / outputs stay fp32). Needed for fp16 TensorRT >= 11 engines')
    return parser.parse_args()

def main():
    args = parse_args()
    
    device = "cpu" if args.force_cpu else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model, config = get_model_from_config(f"my_{args.model_type}", args.config_path)
    
    args.start_check_point = args.checkpoint_path
    load_start_checkpoint(args, model, type_='inference')
    
    
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    
    export_model_to_onnx(
        config=config,
        model=model,
        model_type=args.model_type,
        output_path=args.output_path,
        opset_version=args.opset_version,
        fp16=args.fp16
    )

if __name__ == "__main__":
    main()
