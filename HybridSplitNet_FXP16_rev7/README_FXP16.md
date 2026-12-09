# HybridSplitNet FXP16(MPW NPU rev7) 추론 모델 사용 가이드

## 파일
| 파일 | 내용 |
|---|---|
| `hybridsplitnet_fxp16.py` | 독립 실행 모델. 원본 `model.py`의 `HybridSplitNet`과 클래스명·생성자 인자·state_dict 키가 같고, TransformerBlock에 FXP16 경로가 추가됨 |
| `verify_rtl_bitexact.py` | RTL 비교 스크립트. HEX와 RTL 덤프(`FXP16_SWmodel_handoff_rev7.zip`의 `hex/`, `golden/`)로 블록 출력이 RTL과 같은지 확인 |

## 검증 결과
- FXP를 끈 상태: 원본 `model.py`와 출력 차이 0, 체크포인트 키 strict 로드 통과.
- FXP를 켠 상태: RTL rev7 시뮬레이션 출력 3개 블록(L1T1, L2T1, L2T2) × 16,384픽셀 × 32채널 = 1,572,864개 값이 **전부 비트 단위로 일치**.
  ```
  python verify_rtl_bitexact.py --hex <handoff>/hex --golden <handoff>/golden/gdfn_out_raw_rev7.csv
  ```

필요 패키지: `torch`, `einops` (원본과 동일). `arch.arch_util.LayerNorm2d`가 있으면 그것을, 없으면 같은 수식의 내장 버전을 사용한다.

## 적용 범위
- **FXP16 적용:** 22개 TransformerBlock 내부 전체 (LN → QKV → L2 norm → softmax → S·V → proj_out → residual → LN → SimpleGate FFN → residual).
- **float 유지:** intro conv, CNNBlock, Down/Upsample, skip add, concat, output conv (NPU 미구현 영역).
- 블록 경계: 입력 residual은 Q0.15(±1 포화), LN 입력은 raw, 블록 출력은 Q1.14 (RTL과 동일).

## 사용법
```python
from hybridsplitnet_fxp16 import HybridSplitNet, FxpConfig, compare_float_vs_fxp, FXP_STATS

net = HybridSplitNet()                       # 기존과 동일한 인자
net.load_state_dict(torch.load('ckpt.pth'))  # 기존 체크포인트 그대로 (strict=True 통과)
net.eval()

net.set_fxp(False)   # float (원본과 출력 동일)
y_float = net(x)

net.set_fxp(True)    # FXP16 (RTL rev7 규칙)
y_fxp = net(x)

# 블록별 SQNR + float 대비 PSNR + 포화 통계를 한 번에
r = compare_float_vs_fxp(net, x)
print(r['psnr_float_vs_fxp'], r['block_sqnr_db'])
print(r['stats'])
```
기존 실행 프로그램에서는 모델 생성 직후 `net.set_fxp(True)` 한 줄만 추가하면 된다.
테스트셋 PSNR/SSIM은 기존 평가 코드로 `set_fxp(False)`와 `set_fxp(True)`를 각각 돌려 비교한다.

## FxpConfig 옵션
| 옵션 | 기본값 | 의미 |
|---|---|---|
| `temp_mode` | `'block'` | `'block'`: 블록별 학습 temperature를 Q.15로 양자화 / `'rtl_const'`: 현재 RTL 하드코딩 상수 0x74B8(0.91186)을 전 블록에 사용 |
| `exp_mode` | `'rtl'` | `'rtl'`: RTL exp_poly4 다항식 정수 재현 / `'float'`: 정확한 exp 후 Q.24 반올림 |
| `residual_frac` | 15 | 블록 입력 residual 포맷 (RTL Q0.15, 16b) |
| `recip_mode` / `rsqrt_mode` | `'rtl'` | softmax 역수, LN·L2 rsqrt의 Newton-Raphson 근사를 RTL 그대로 재현 / `'exact'`: 정확값 |
| `collect_stats` | True | 양자화 지점별 포화 횟수 수집 (`FXP_STATS.report()`) |

## 주의
- FXP 모드는 블록 내부를 float64로 계산한다(RTL 37/38b 누산기 재현). GPU에서도 동작하지만 float 대비 느리다.
- FXP 모드는 추론 전용이다(`torch.no_grad`). QAT가 필요하면 별도 STE 버전이 필요하다.
- **temperature:** 현재 RTL은 0x74B8 하나를 모든 블록에 쓴다. 칩 동작 그대로의 저하를 보려면 `temp_mode='rtl_const'`, 양자화 자체의 저하만 보려면 기본값 `'block'`을 쓴다. 두 값을 모두 보고하는 것을 권장한다.
- **포화:** `res_in`(블록 입력 ±1 초과)과 `blk_out`(±2 초과) 포화 비율이 크면 그 블록이 저하의 주원인이다.
- exp, reciprocal, rsqrt 근사까지 RTL과 같게 재현한다. RTL rsqrt는 정확한 1/√x 대비 최대 0.14% 오차가 있어 이 영향도 저하도에 포함된다.
- 체크포인트 → HEX 대조 시: 1x1 가중치 HEX는 줄 0이 출력 채널 31(역순)이고, FFN `project_in`은 출력 채널 0~31/32~63/64~95/96~127이 `ffn_project_in_weight_0~3`에 대응한다.
