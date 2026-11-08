# Int8 quantization of the shipped encoder (seed 42), test set, this laptop's CPU

| Variant | Intent macro-F1 | Mood macro-F1 | CPU median ms | Size MB |
|---|---|---|---|---|
| PyTorch fp32 | 0.782 | 0.681 | 53 | 1129 |
| ONNX fp32 | 0.782 | 0.681 | 35 | 1110 |
| ONNX int8, dynamic, per-tensor | 0.694 | 0.567 | 11 | 278 |
| ONNX int8, dynamic, per-channel, MatMul only | 0.705 | 0.577 | 12.5 | 856 |

Conclusion: the ONNX export is lossless (identical scores to PyTorch) and 1.5x faster. Dynamic int8 quantization makes it 3x faster and
4x smaller but costs 9 macro-F1 points on intent and 11 on mood, which is too much, so **the shipped CPU artifact is ONNX fp32**.
Calibrated static quantization or quantization-aware training might recover the loss; not tried.
