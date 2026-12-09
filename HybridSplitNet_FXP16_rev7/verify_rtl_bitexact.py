"""
verify_rtl_bitexact.py
---------------------------------------------------------------------------------
hybridsplitnet_fxp16.TransformerBlock(FXP 모드)가 RTL rev7 과 비트 단위로 같은지 확인한다.
RTL 시뮬레이션에 쓴 HEX(입력 이미지, 3x3 conv, 블록 가중치)로
  3x3 conv(RTL 규칙) -> TransformerBlock(FXP) -> gdfn_out(Q1.14 정수)
를 계산해서 RTL 덤프 gdfn_out_raw_rev7.csv 와 비교한다.

  frame 0 = L1T1 (hex/layer1/stage1_transformer1_*)
  frame 1 = L2T1 (hex/layer2/stage2_transformer1_*)
  frame 2 = L2T2 (hex/layer2/stage2_transformer2_*)

사용: python verify_rtl_bitexact.py --hex <FXP16_SWmodel_handoff_rev7/hex> --golden <.../golden/gdfn_out_raw_rev7.csv>

HEX 포맷 메모
  - 한 줄의 가장 오른쪽 4자리 = 원소 0
  - 1x1 가중치: 32줄, **줄 0 = 출력 채널 31** (줄 순서 역순), 워드 i = 입력 채널 i
  - 3x3 가중치: 32줄(줄 l = 출력 채널 l) x 9 tap(행 우선) x [ch0, ch1, ch2, pad]
  - 입력 이미지: 130x130 줄 x 3워드 (원소 0,1,2 = 3x3 가중치 ch0,1,2 와 대응)
  - RTL temperature 는 상수 0x74B8 -> temp_mode='rtl_const' 로 비교
"""
import argparse
import csv

import numpy as np
import torch

import hybridsplitnet_fxp16 as Q


def read_hex(path):
    rows = []
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        w = [int(line[i:i + 4], 16) for i in range(0, len(line), 4)][::-1]
        rows.append([v - 65536 if v >= 32768 else v for v in w])
    return np.array(rows, dtype=np.float64)


def conv3x3_rtl(img, w3, b3):
    """conv_top: acc(frac 29) >>> 3 (floor) + bias(Q1.13)<<13 -> frac 26."""
    k = torch.tensor(w3.reshape(32, 9, 4)[:, :, :3].reshape(32, 3, 3, 3)).permute(0, 3, 1, 2)
    x = torch.tensor(img.reshape(130, 130, 3)).permute(2, 0, 1)[None]
    acc = torch.nn.functional.conv2d(x, k)
    c = torch.floor(acc / 8) + torch.tensor(b3).view(1, 32, 1, 1) * 2 ** 13
    return c / 2 ** 26


def build_block(hexdir, prefix):
    def L(n, frac):
        a = read_hex('%s/%s%s.hex' % (hexdir, prefix, n))
        if a.shape[0] == 32:
            a = a[::-1]                     # 1x1 weight : line 0 = output channel 31
        return torch.tensor(a.copy()) / 2 ** frac
    blk = Q.TransformerBlock(32, 1, 2, False, 'WithBias').double()
    with torch.no_grad():
        blk.attn.qkv.weight.copy_(torch.cat([L('attn_q_weight', 14), L('attn_k_weight', 14),
                                             L('attn_v_weight', 14)])[:, :, None, None])
        blk.attn.project_out.weight.copy_(L('attn_project_out_weight', 14)[:, :, None, None])
        blk.ffn.project_in.weight.copy_(torch.cat([L('ffn_project_in_weight_%d' % i, 14)
                                                   for i in range(4)])[:, :, None, None])
        blk.ffn.project_out.weight.copy_(L('ffn_project_out_weight', 14)[:, :, None, None])
        blk.norm1.body.weight.copy_(L('norm1_body_weight', 13)[0])
        blk.norm1.body.bias.copy_(L('norm1_body_bias', 13)[0])
        blk.norm2.body.weight.copy_(L('norm2_body_weight', 13)[0])
        blk.norm2.body.bias.copy_(L('norm2_body_bias', 13)[0])
    blk.fxp_cfg = Q.FxpConfig(temp_mode='rtl_const', collect_stats=False)
    return blk


def load_golden(path):
    out = {}
    with open(path) as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            fr, px = int(row[0]), int(row[1])
            out.setdefault(fr, np.zeros((128 * 128, 32)))[px] = [float(v) for v in row[4:36]]
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--hex', required=True)
    ap.add_argument('--golden', required=True)
    a = ap.parse_args()

    x = conv3x3_rtl(read_hex(a.hex + '/002_128x128_q15_zero_padded_BGR.hex'),
                    read_hex(a.hex + '/weight_3x3.hex'), read_hex(a.hex + '/bias_3x3.hex')[:, 0])
    gold = load_golden(a.golden)
    sets = [(0, 'layer1', 'stage1_transformer1_'), (1, 'layer2', 'stage2_transformer1_'),
            (2, 'layer2', 'stage2_transformer2_')]
    with torch.no_grad():
        for fr, sub, pref in sets:
            o = torch.round(build_block(a.hex + '/' + sub, pref)(x) * 2 ** 14)[0]
            mine = o.permute(1, 2, 0).reshape(-1, 32).numpy()
            d = np.abs(mine - gold[fr])
            print('frame %d (%s): %d values, exact match %.4f %%, max |diff| %d LSB'
                  % (fr, pref[:-1], d.size, 100 * np.mean(d == 0), d.max()))
