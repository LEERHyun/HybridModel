from hybridsplitnet_fxp16 import HybridSplitNet, FxpConfig   # from arch import HybridSplitNet 대신

MODE = 'fxp16'     # 'fp16' : 기존 결과 / 'fp32' : 참고 기준 / 'fxp16' : NPU(RTL) 결과

use_fxp = (MODE == 'fxp16')
dtype   = torch.float16 if MODE == 'fp16' else torch.float32   # FXP16은 반드시 FP32

net = HybridSplitNet(base_channels=32, fxp=use_fxp)
checkpoint = torch.load('checkpoint/best_model_fp16.pth', map_location=device, weights_only=False)
if 'model_state_dict' in checkpoint:
    checkpoint = checkpoint['model_state_dict']
ckpt_dtypes = {v.dtype for v in checkpoint.values() if torch.is_tensor(v)}
net.load_state_dict(checkpoint)
net.to(device, dtype)
net.eval()