# HybridModel

 
### Predict 사용 방법
 
```bash
python predict.py --model_path <checkpoint.pth> --noisy_image <noisy.png> [options]
```
 
### Arguments
 
|---|---|---|---|
| `--model_path` | 체크포인트 경로 (`.pth`) |
| `--noisy_image` | Input 이미지 |
| `--gt_image` |  Ground Truth 이미지(필수 x) |
| `--output_path` | 저장경로 및 이미지 파일(필수x)|
| `--precision` | | `fp16` | Inference precision: `fp16` or `fp32` |
| `--ffn_expansion_factor` | | ffn_expansion_factor |
