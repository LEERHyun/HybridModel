"""
hybridsplitnet_fxp16.py
=======================================================================================
HybridSplitNet + MPW NPU rev7 FXP16 emulation (TransformerBlock only)

* 원본 model.py 의 HybridSplitNet 과 클래스명 / 생성자 인자 / state_dict 키가 동일
  -> 기존 체크포인트를 그대로 load_state_dict() 할 수 있다.
* model.set_fxp(True)  : 모든 TransformerBlock 내부를 RTL(rev7)과 같은 fraction bit /
                         반올림 / 포화 규칙으로 계산 (PTQ, 재학습 없음)
  model.set_fxp(False) : 원본 float 동작과 동일
* Transformer 이외(intro conv, CNNBlock, Down/Upsample, skip add, concat, output conv)는
  항상 float 그대로 둔다 (NPU 미구현 영역).
* FXP 모드의 블록 내부 연산은 float64 로 수행한다 (RTL 37/38b 누산기를 무손실로 표현).
  블록 입출력은 호출 측 dtype 으로 되돌린다.

RTL 대응표 (FXP16_quant_spec_rev7.csv 번호)
  블록 입력  -> residual  Q0.15 FLOOR SAT                (#3, u_quant_conv_out)
             -> LN 입력   frac 26 격자 (raw, 양자화 없음)  (#2)
  LN1        mean/var floor, eps = 671 LSB^2, out Q2.13 FLOOR SAT  (#4~6)
  qkv 1x1    frac 27 무손실 -> Q,K Q2.13 / V Q1.14 FLOOR SAT       (#7~9)
  L2 norm    양자화 전 Q/K(frac 27)로 sum(x^2)+671 -> 1/||x|| Q.21 (#10)
  QK^T       frac 26 -> x(1/||q||) round 26 -> x(1/||k||) round 28 (#11~12, scale32 +0.5LSB)
  temperature x T(Q.15) +2^14 >>>15 (round half up, frac 28)      (#13)
  softmax    max 차감 -> exp_poly4 (RTL 정수 재현, Q.24) -> sum ->
             floor(2^48/sum) -> round(e*y >> 34) = Q1.14            (#14~16)
  S.V        frac 28 무손실 -> Q1.14 FLOOR SAT                      (#17~18)
  proj_out   frac 28 무손실, + residual -> mdta_out (무손실)        (#19~20)
  LN2        입력 frac 28, out Q2.13                                (#21)
  project_in frac 27 무손실 -> a,b,c,d (각 dim 채널)               (#22)
  SimpleGate a*b, c*d -> Q2.16 18b NEAREST SAT -> 곱 -> Q2.13 FLOOR SAT (#23~25)
  project_out frac 27 -> + mdta_out -> 블록 출력 Q1.14 FLOOR SAT    (#26~28)
  가중치     1x1 Q1.14, LN gamma/beta Q2.13, temperature Q.15 (round-to-nearest, SAT)

근사 연산도 RTL 그대로 재현한다: exp_poly4(정수, RTL 과 6004/6004 일치), recip NR 4회(정수,
4003/4003 일치), rsqrt NR 4회(LN·L2, float64 재현, 99.7% 일치 / 최대 1 LSB).
검증: RTL rev7 시뮬레이션 덤프(gdfn_out_raw_rev7.csv) 3개 블록(L1T1, L2T1, L2T2) x 16384 px x 32 ch
= 1,572,864 값 전부 비트 일치 (verify_rtl_bitexact.py, temp_mode='rtl_const').
=======================================================================================
"""
import math
import numbers
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

try:  # 원본 프로젝트 환경이면 그대로 사용
    from arch.arch_util import LayerNorm2d
except Exception:  # 독립 실행용 (NAFNet LayerNorm2d 와 동일 수식 / 파라미터 이름)
    class LayerNorm2d(nn.Module):
        def __init__(self, channels, eps=1e-6):
            super().__init__()
            self.register_parameter('weight', nn.Parameter(torch.ones(channels)))
            self.register_parameter('bias', nn.Parameter(torch.zeros(channels)))
            self.eps = eps

        def forward(self, x):
            mu = x.mean(1, keepdim=True)
            var = (x - mu).pow(2).mean(1, keepdim=True)
            y = (x - mu) / (var + self.eps).sqrt()
            return self.weight.view(1, -1, 1, 1) * y + self.bias.view(1, -1, 1, 1)


#######################################################################################
# FXP16 configuration / primitives
#######################################################################################
@dataclass
class FxpConfig:
    enable: bool = True
    # 'block'     : 블록마다 학습된 temperature 를 Q.15 로 양자화해서 사용
    # 'rtl_const' : 현재 RTL 하드코딩 상수 0x74B8 (=0.91186) 를 모든 블록에 사용
    temp_mode: str = 'block'
    temp_rtl_const: int = 0x74B8
    exp_mode: str = 'rtl'          # 'rtl' : exp_poly4_pipe 정수 재현 / 'float' : exp 후 Q.24 반올림
    recip_mode: str = 'rtl'        # 'rtl' : recip Newton-Raphson 4회 정수 재현 / 'exact' : floor(2^48/sum)
    rsqrt_mode: str = 'rtl'        # 'rtl' : rsqrt Newton-Raphson 4회 재현 (LN, L2) / 'exact' : 정확한 1/sqrt
    residual_frac: int = 15        # 블록 입력 residual 포맷 (RTL: Q0.15 16b)
    ln1_in_frac: int = 26          # LN1 입력 격자 (RTL: conv 출력 frac 26)
    ln2_in_frac: int = 28          # LN2 입력 격자 (RTL: mdta_out frac 28)
    ln_eps_code: int = 671         # 분산에 더하는 정수 (LSB^2 단위)
    l2_eps_code: int = 671         # 제곱합(frac 54)에 더하는 정수
    collect_stats: bool = True     # 포화 통계 수집
    compute_dtype: torch.dtype = torch.float64


def _rnd(x, frac, mode='floor'):
    s = x * (2.0 ** frac)
    return torch.floor(s + 0.5) if mode == 'nearest' else torch.floor(s)


def _grid(x, frac):
    """RTL 내부 >>> (포화 없음): 2^-frac 격자로 floor."""
    return torch.floor(x * (2.0 ** frac)) / (2.0 ** frac)


class _Stats:
    """{block_name: {point: [n_sat, n_total]}} + 블록 입력 max|x|."""
    def __init__(self):
        self.d = {}

    def add(self, blk, point, n_sat, n_tot):
        e = self.d.setdefault(blk, {}).setdefault(point, [0, 0])
        e[0] += n_sat
        e[1] += n_tot

    def reset(self):
        self.d = {}

    def report(self, only_nonzero=False):
        lines = ['%-28s %-14s %12s %12s %9s' % ('block', 'point', 'saturated', 'total', 'ratio(%)')]
        for b, pts in self.d.items():
            for p, (s, t) in pts.items():
                if p == 'in_absmax':
                    continue
                if only_nonzero and s == 0:
                    continue
                lines.append('%-28s %-14s %12d %12d %9.4f' % (b, p, s, t, 100.0 * s / max(t, 1)))
            if 'in_absmax' in pts:
                lines.append('%-28s %-14s %12.4f' % (b, 'in_absmax', pts['in_absmax'][0]))
        return '\n'.join(lines)


FXP_STATS = _Stats()


def _q(x, frac, w=16, mode='floor', sat=True, blk=None, point=None, cfg=None):
    """quantize.v 와 동일: 실수 -> w-bit signed Q(.frac) 격자 값 (실수로 반환)."""
    s = _rnd(x, frac, mode)
    if sat:
        lo, hi = -(2 ** (w - 1)), 2 ** (w - 1) - 1
        if cfg is not None and cfg.collect_stats and blk is not None:
            FXP_STATS.add(blk, point, int(((s > hi) | (s < lo)).sum()), s.numel())
        s = torch.clamp(s, lo, hi)
    return s / (2.0 ** frac)


def _qparam(p, frac, w=16, dtype=torch.float64):
    """가중치 -> HEX 와 같은 16b 코드 값 (round-to-nearest, SAT)."""
    p = p.detach().to(dtype)
    s = torch.clamp(torch.floor(p * 2.0 ** frac + 0.5), -(2 ** (w - 1)), 2 ** (w - 1) - 1)
    return s / 2.0 ** frac


# exp_poly4_pipe.v constants
_LN2_S, _INV_LN2_S = 0x58B9, 0x5C55          # Q.15, Q.14
_C24, _C6, _C2, _C1 = 683, 2731, 8192, 16384  # Q2.14


def _exp_rtl_code(xc):
    """exp_poly4_pipe (IN_FRAC=28, OUT_FRAC=24, N_POS_MAX=2) 정수 재현.
    xc: x*2^28 정수값 텐서(float64, x<=0). 반환: e_val 정수 코드 (Q.24)."""
    n = torch.floor((xc * _INV_LN2_S + 2.0 ** 41) / 2.0 ** 42)          # round(x/ln2)
    r_full = xc - n * _LN2_S * 2.0 ** 13                                  # frac 28
    r = torch.floor((r_full + 2.0 ** 13) / 2.0 ** 14)                     # Q1.14
    hm = lambda a, b: torch.floor((a * b + 8192.0) / 16384.0)
    A = _C6 + hm(r, _C24)
    B = _C2 + hm(r, A)
    C = _C1 + hm(r, B)
    er = _C1 + hm(r, C)                                                   # Q2.14
    sa = 2.0 - n
    pre = torch.floor(er * 2.0 ** 13 / 2.0 ** sa)                         # er<<13 >>> sa
    e = torch.floor((pre + 1.0) / 2.0)
    e = torch.where(sa >= 64, torch.zeros_like(e), e)
    e = torch.where(sa < 0, torch.full_like(e, 2.0 ** 31 - 1), e)
    return e


def _rsqrt_rtl(xint, FY):
    """rsqrt_top_pipelined (NITER=4) 재현: seed 2^-ceil(floor(log2 x)/2) 후 Newton-Raphson 4회.
    xint: 정수값 텐서(float64, 53b 초과 가능). 반환: ~1/sqrt(xint), 2^-FY 격자 floor.
    (RTL 대비 99.7% 비트 일치, 나머지 1 LSB. 정확값 대비 RTL 최대 상대오차 ~1.4e-3 을 그대로 재현)"""
    _, e = torch.frexp(xint)
    k = torch.floor(e.to(xint.dtype) / 2.0)                 # ((p+1)>>1), p = e-1
    y = torch.pow(2.0, -k)
    for _ in range(4):
        y = y * (1.5 - 0.5 * xint * y * y)
    return torch.floor(y * 2.0 ** FY) / 2.0 ** FY


def _recip_rtl(S):
    """recip_top_pipelined (WX=30, FY=48, WY=32, NITER=4) 정수 재현. S: 정수값 텐서(float64).
    반환: y ~= 2^48/S (RTL Newton-Raphson 결과, float64 정수값)."""
    x = S.to(torch.int64)
    p = torch.floor(torch.log2(x.double())).to(torch.int64)
    fix = (torch.bitwise_left_shift(torch.ones_like(x), p) > x).to(torch.int64)   # log2 반올림 오차 보정
    p = p - fix
    fix = (torch.bitwise_left_shift(torch.ones_like(x), p + 1) <= x).to(torch.int64)
    p = p + fix
    is_pow2 = (torch.bitwise_and(x, x - 1) == 0).to(torch.int64)
    k = p + (1 - is_pow2)
    y = torch.bitwise_left_shift(torch.ones_like(x), 48 - k)
    M50 = (1 << 50) - 1
    for _ in range(4):
        xy = x * y                                                    # <= 2^62
        resid = torch.bitwise_and((1 << 49) - xy, M50)                # (2 - x*y) 하위 50b
        rh, rl = torch.bitwise_right_shift(resid, 25), torch.bitwise_and(resid, (1 << 25) - 1)
        a, b = y * rh, y * rl                                         # y*resid = a*2^25 + b
        ahi, alo = torch.bitwise_right_shift(a, 23), torch.bitwise_and(a, (1 << 23) - 1)
        y = ahi + torch.bitwise_right_shift(alo * (1 << 25) + b, 48)  # (y*resid) >> 48
        y = torch.bitwise_and(y, (1 << 32) - 1)                       # WY=32
    return y.double()


#######################################################################################
# Upsample, Downsample, Concatenation (원본과 동일)
#######################################################################################
class Downsample(nn.Module):
    def __init__(self, n_feat):
        super(Downsample, self).__init__()
        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat // 2, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelUnshuffle(2))

    def forward(self, x):
        return self.body(x)


class Upsample(nn.Module):
    def __init__(self, n_feat):
        super(Upsample, self).__init__()
        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat * 2, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelShuffle(2))

    def forward(self, x):
        return self.body(x)


def concat_tensor(x1, x2):
    return torch.cat((x1, x2), dim=1)


#######################################################################################
# Transformer Module (float 경로는 원본과 동일, FXP 경로 추가)
#######################################################################################
def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')


def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)
        assert len(normalized_shape) == 1
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)
        assert len(normalized_shape) == 1
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight


class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        self.LayerNorm_type = LayerNorm_type
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)


class SimpleGate(nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForward, self).__init__()
        hidden_features = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden_features * 2, kernel_size=1, bias=bias)
        self.sg = SimpleGate()
        self.project_out = nn.Conv2d(hidden_features // 2, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x1, x2 = self.project_in(x).chunk(2, dim=1)
        x = self.sg(x1) * self.sg(x2)
        x = self.project_out(x)
        return x


class Attention(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super(Attention, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=1)
        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)
        out = (attn @ v)
        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)
        out = self.project_out(out)
        return out


def _conv1x1(x, w):
    """1x1 conv (bias 없음): x [B,Cin,H,W], w [Cout,Cin,1,1]."""
    return torch.einsum('oc,bchw->bohw', w[:, :, 0, 0], x)


def _ln_fxp(x, gamma, beta, fin, cfg, blk, point):
    """LayerNorm.v + layernorm_affine.v : 채널 방향 정규화, 출력 Q2.13 FLOOR SAT.
    x 는 2^-fin 격자 값. mean = sum>>>log2(C), var = sum(d^2)>>>log2(C) + 671, rsqrt(FY=52)."""
    C = x.shape[1]
    xc = x * 2.0 ** fin                                                   # 정수 코드
    mu = torch.floor(xc.sum(1, keepdim=True) / C)
    d = xc - mu
    var = torch.floor((d * d).sum(1, keepdim=True) / C) + cfg.ln_eps_code
    if cfg.rsqrt_mode == 'rtl':
        r = _rsqrt_rtl(var, 52)
    else:
        r = torch.floor(2.0 ** 52 / torch.sqrt(var)) / 2.0 ** 52
    nrm = d * r                                                           # Q.52 (실수값)
    y = nrm * gamma.view(1, -1, 1, 1) + beta.view(1, -1, 1, 1)
    return _q(y, 13, blk=blk, point=point, cfg=cfg)


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type):
        super(TransformerBlock, self).__init__()
        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = Attention(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)
        self.fxp_cfg = None        # FxpConfig 이면 FXP 경로
        self.fxp_name = ''

    def forward(self, x):
        if self.fxp_cfg is not None and self.fxp_cfg.enable:
            return self.forward_fxp(x)
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x

    # ------------------------------------------------------------------------------
    @torch.no_grad()
    def forward_fxp(self, x_in):
        cfg, nm = self.fxp_cfg, self.fxp_name
        if self.norm1.LayerNorm_type == 'BiasFree':
            raise NotImplementedError('RTL LayerNorm 은 WithBias 구조만 지원')
        if self.attn.qkv.bias is not None:
            raise NotImplementedError('RTL 1x1 conv 는 bias 없음 (bias=False 모델만 지원)')
        cd = cfg.compute_dtype
        x = x_in.to(cd)
        B, C, H, W = x.shape
        nh = self.attn.num_heads
        if cfg.collect_stats:
            e = FXP_STATS.d.setdefault(nm, {}).setdefault('in_absmax', [0.0, 0])
            e[0] = max(e[0], float(x.abs().max()))

        # ---- parameters (HEX 와 동일 격자) ----
        w_qkv = _qparam(self.attn.qkv.weight, 14, dtype=cd)
        w_ao = _qparam(self.attn.project_out.weight, 14, dtype=cd)
        w_pi = _qparam(self.ffn.project_in.weight, 14, dtype=cd)
        w_po = _qparam(self.ffn.project_out.weight, 14, dtype=cd)
        g1, b1 = _qparam(self.norm1.body.weight, 13, dtype=cd), _qparam(self.norm1.body.bias, 13, dtype=cd)
        g2, b2 = _qparam(self.norm2.body.weight, 13, dtype=cd), _qparam(self.norm2.body.bias, 13, dtype=cd)
        if cfg.temp_mode == 'rtl_const':
            T = torch.full((nh, 1, 1), cfg.temp_rtl_const / 2.0 ** 15, dtype=cd, device=x.device)
        else:
            T = _qparam(self.attn.temperature, 15, dtype=cd).to(x.device)

        # ---- block input boundary ----
        res = _q(x, cfg.residual_frac, blk=nm, point='res_in', cfg=cfg)        # Q0.15 SAT
        x_ln = _grid(x, cfg.ln1_in_frac)                                        # raw frac 26

        # ================= MDTA =================
        y = _ln_fxp(x_ln, g1, b1, cfg.ln1_in_frac, cfg, nm, 'ln1_out')         # Q2.13
        qkv = _conv1x1(y, w_qkv)                                                # frac 27
        qr, kr, vr = qkv.chunk(3, dim=1)
        q = _q(qr, 13, blk=nm, point='q', cfg=cfg)
        k = _q(kr, 13, blk=nm, point='k', cfg=cfg)
        v = _q(vr, 14, blk=nm, point='v', cfg=cfg)
        hd = lambda t: rearrange(t, 'b (head c) h w -> b head c (h w)', head=nh)
        q, k, v, qr, kr = hd(q), hd(k), hd(v), hd(qr), hd(kr)

        # L2 norm : raw Q/K (frac 27) 기준
        def inv_norm(t):                                                    # Layer2Norm + rsqrt(FY=48)
            ss = ((t * 2.0 ** 27) ** 2).sum(-1) + cfg.l2_eps_code               # sum(x_int^2) + 671
            if cfg.rsqrt_mode == 'rtl':
                r = _rsqrt_rtl(ss, 48)
            else:
                r = torch.floor(2.0 ** 48 / torch.sqrt(ss)) / 2.0 ** 48
            return r * 2.0 ** 27                                            # 1/||x|| (Q.21 격자)
        inq, ink = inv_norm(qr), inv_norm(kr)
        g = q @ k.transpose(-2, -1)                                             # frac 26
        g = _rnd(g * inq.unsqueeze(-1), 26, 'nearest') / 2.0 ** 26              # u_scale_q (+0.5 LSB)
        g = _rnd(g * ink.unsqueeze(-2), 28, 'nearest') / 2.0 ** 28              # u_scale_k (+0.5 LSB)
        t = _rnd(g * T, 28, 'nearest') / 2.0 ** 28                              # temperature

        # softmax
        xm = (t - t.amax(-1, keepdim=True)) * 2.0 ** 28                         # code, <=0
        if cfg.exp_mode == 'rtl':
            e = _exp_rtl_code(xm)
        else:
            e = torch.floor(torch.exp(xm / 2.0 ** 28) * 2.0 ** 24 + 0.5)
        S = e.sum(-1, keepdim=True)
        yr = _recip_rtl(S) if cfg.recip_mode == 'rtl' else torch.floor(2.0 ** 48 / S)   # recip Q.48
        p = torch.floor(e * yr / 2.0 ** 34 + 0.5) / 2.0 ** 14                   # Q1.14

        sv = p @ v                                                              # frac 28
        sv = rearrange(sv, 'b head c (h w) -> b (head c) h w', head=nh, h=H, w=W)
        sv = _q(sv, 14, blk=nm, point='mdta_sv', cfg=cfg)                       # Q1.14
        m = _conv1x1(sv, w_ao) + res                                            # mdta_out frac 28

        # ================= GDFN =================
        y2 = _ln_fxp(_grid(m, cfg.ln2_in_frac), g2, b2, cfg.ln2_in_frac, cfg, nm, 'ln2_out')
        hcat = _conv1x1(y2, w_pi)                                               # frac 27
        a, b_, c_, d_ = hcat.chunk(4, dim=1)
        e1 = _q(a * b_, 16, w=18, mode='nearest', blk=nm, point='sg_ab', cfg=cfg)   # Q2.16
        e2 = _q(c_ * d_, 16, w=18, mode='nearest', blk=nm, point='sg_cd', cfg=cfg)
        sg = _q(e1 * e2, 13, blk=nm, point='sg_out', cfg=cfg)                   # Q2.13
        o = _conv1x1(sg, w_po) + m                                              # frac 28
        out = _q(o, 14, blk=nm, point='blk_out', cfg=cfg)                       # Q1.14
        return out.to(x_in.dtype)


#######################################################################################
# CNN Module (원본과 동일)
#######################################################################################
class CNNBlock(nn.Module):
    def __init__(self, base_channels):
        super().__init__()
        self.dwconv = nn.Conv2d(in_channels=base_channels, out_channels=base_channels * 2, kernel_size=3, padding=1,
                                stride=1, groups=base_channels, bias=True)
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels=base_channels, out_channels=base_channels, kernel_size=1, padding=0, stride=1,
                      groups=1, bias=True),
        )
        self.sg = SimpleGate()
        self.norm1 = LayerNorm2d(base_channels)
        self.beta = nn.Parameter(torch.zeros((1, base_channels, 1, 1)), requires_grad=True)

    def forward(self, inp):
        x = inp
        x = self.norm1(x)
        x = self.dwconv(x)
        x = self.sg(x)
        y = inp + x * self.beta
        return y


#######################################################################################
# Hybrid Split Network (구조/forward 는 원본과 동일, FXP 제어 메서드 추가)
#######################################################################################
class HybridSplitNet(nn.Module):
    def __init__(self, input_channels=3, base_channels=32, num_heads=[1, 1, 1, 1], ffn_expansion_factor=2, bias=False,
                 LayerNorm_type='WithBias', fxp=False, fxp_cfg=None):
        super(HybridSplitNet, self).__init__()

        self.intro = nn.Conv2d(input_channels, base_channels, 3, 1, 1)

        self.stage1_transformer1 = TransformerBlock(base_channels, num_heads[0], ffn_expansion_factor, bias, LayerNorm_type)
        self.stage1_cnn1 = CNNBlock(base_channels)
        self.downsample1_t1 = Downsample(base_channels)
        self.downsample1_c1 = Downsample(base_channels)

        self.stage2_transformer1 = TransformerBlock(base_channels, num_heads[1], ffn_expansion_factor, bias, LayerNorm_type)
        self.stage2_cnn1 = CNNBlock(base_channels)
        self.stage2_transformer2 = TransformerBlock(base_channels, num_heads[1], ffn_expansion_factor, bias, LayerNorm_type)
        self.stage2_cnn2 = CNNBlock(base_channels)
        self.downsample2_t1 = Downsample(base_channels)
        self.downsample2_c1 = Downsample(base_channels)
        self.downsample2_t2 = Downsample(base_channels)
        self.downsample2_c2 = Downsample(base_channels)

        self.stage3_transformer1 = TransformerBlock(base_channels, num_heads[2], ffn_expansion_factor, bias, LayerNorm_type)
        self.stage3_cnn1 = CNNBlock(base_channels)
        self.stage3_transformer2 = TransformerBlock(base_channels, num_heads[2], ffn_expansion_factor, bias, LayerNorm_type)
        self.stage3_cnn2 = CNNBlock(base_channels)
        self.stage3_transformer3 = TransformerBlock(base_channels, num_heads[2], ffn_expansion_factor, bias, LayerNorm_type)
        self.stage3_cnn3 = CNNBlock(base_channels)
        self.stage3_transformer4 = TransformerBlock(base_channels, num_heads[2], ffn_expansion_factor, bias, LayerNorm_type)
        self.stage3_cnn4 = CNNBlock(base_channels)
        self.downsample3_t1 = Downsample(base_channels)
        self.downsample3_c1 = Downsample(base_channels)
        self.downsample3_t2 = Downsample(base_channels)
        self.downsample3_c2 = Downsample(base_channels)
        self.downsample3_t3 = Downsample(base_channels)
        self.downsample3_c3 = Downsample(base_channels)
        self.downsample3_t4 = Downsample(base_channels)
        self.downsample3_c4 = Downsample(base_channels)

        self.bottleneck_transformer1 = TransformerBlock(base_channels, num_heads[3], ffn_expansion_factor, bias, LayerNorm_type)
        self.bottleneck_cnn1 = CNNBlock(base_channels)
        self.bottleneck_transformer2 = TransformerBlock(base_channels, num_heads[3], ffn_expansion_factor, bias, LayerNorm_type)
        self.bottleneck_cnn2 = CNNBlock(base_channels)
        self.bottleneck_transformer3 = TransformerBlock(base_channels, num_heads[3], ffn_expansion_factor, bias, LayerNorm_type)
        self.bottleneck_cnn3 = CNNBlock(base_channels)
        self.bottleneck_transformer4 = TransformerBlock(base_channels, num_heads[3], ffn_expansion_factor, bias, LayerNorm_type)
        self.bottleneck_cnn4 = CNNBlock(base_channels)
        self.bottleneck_transformer5 = TransformerBlock(base_channels, num_heads[3], ffn_expansion_factor, bias, LayerNorm_type)
        self.bottleneck_cnn5 = CNNBlock(base_channels)
        self.bottleneck_transformer6 = TransformerBlock(base_channels, num_heads[3], ffn_expansion_factor, bias, LayerNorm_type)
        self.bottleneck_cnn6 = CNNBlock(base_channels)
        self.bottleneck_transformer7 = TransformerBlock(base_channels, num_heads[3], ffn_expansion_factor, bias, LayerNorm_type)
        self.bottleneck_cnn7 = CNNBlock(base_channels)
        self.bottleneck_transformer8 = TransformerBlock(base_channels, num_heads[3], ffn_expansion_factor, bias, LayerNorm_type)
        self.bottleneck_cnn8 = CNNBlock(base_channels)

        self.upsample3_t1 = Upsample(base_channels * 2)
        self.upsample3_c1 = Upsample(base_channels * 2)
        self.upsample3_t2 = Upsample(base_channels * 2)
        self.upsample3_c2 = Upsample(base_channels * 2)
        self.upsample3_t3 = Upsample(base_channels * 2)
        self.upsample3_c3 = Upsample(base_channels * 2)
        self.upsample3_t4 = Upsample(base_channels * 2)
        self.upsample3_c4 = Upsample(base_channels * 2)

        self.dec3_transformer1 = TransformerBlock(base_channels, num_heads[2], ffn_expansion_factor, bias, LayerNorm_type)
        self.dec3_cnn1 = CNNBlock(base_channels)
        self.dec3_transformer2 = TransformerBlock(base_channels, num_heads[2], ffn_expansion_factor, bias, LayerNorm_type)
        self.dec3_cnn2 = CNNBlock(base_channels)
        self.dec3_transformer3 = TransformerBlock(base_channels, num_heads[2], ffn_expansion_factor, bias, LayerNorm_type)
        self.dec3_cnn3 = CNNBlock(base_channels)
        self.dec3_transformer4 = TransformerBlock(base_channels, num_heads[2], ffn_expansion_factor, bias, LayerNorm_type)
        self.dec3_cnn4 = CNNBlock(base_channels)

        self.upsample2_t1 = Upsample(base_channels * 2)
        self.upsample2_c1 = Upsample(base_channels * 2)
        self.upsample2_t2 = Upsample(base_channels * 2)
        self.upsample2_c2 = Upsample(base_channels * 2)

        self.dec2_transformer1 = TransformerBlock(base_channels, num_heads[1], ffn_expansion_factor, bias, LayerNorm_type)
        self.dec2_cnn1 = CNNBlock(base_channels)
        self.dec2_transformer2 = TransformerBlock(base_channels, num_heads[1], ffn_expansion_factor, bias, LayerNorm_type)
        self.dec2_cnn2 = CNNBlock(base_channels)

        self.upsample1_t1 = Upsample(base_channels * 2)
        self.upsample1_c1 = Upsample(base_channels * 2)

        self.dec1_transformer1 = TransformerBlock(base_channels, num_heads[0], ffn_expansion_factor, bias, LayerNorm_type)
        self.dec1_cnn1 = CNNBlock(base_channels)

        self.output = nn.Conv2d(base_channels * 2, input_channels, 3, 1, 1)
        self.padder_size = 2 ** 4

        for n, mod in self.named_modules():
            if isinstance(mod, TransformerBlock):
                mod.fxp_name = n
        self.set_fxp(fxp, fxp_cfg)

    # ------------------------------------------------------------------------------
    def set_fxp(self, enable=True, cfg=None):
        """enable=True : 모든 TransformerBlock 을 FXP16(RTL rev7) 경로로 전환."""
        cfg = cfg if cfg is not None else FxpConfig()
        for mod in self.modules():
            if isinstance(mod, TransformerBlock):
                mod.fxp_cfg = cfg if enable else None
        return self

    def transformer_blocks(self):
        return [(n, m) for n, m in self.named_modules() if isinstance(m, TransformerBlock)]

    # ------------------------------------------------------------------------------
    def forward(self, input_tensor):
        B, C, H, W = input_tensor.shape
        inp = self.check_image_size(input_tensor)

        x = self.intro(inp)

        t1 = self.stage1_transformer1(x)
        c1 = self.stage1_cnn1(x)
        skip1_t, skip1_c = t1, c1
        t1 = self.downsample1_t1(t1)
        c1 = self.downsample1_c1(c1)
        t1_1, t1_2 = t1.chunk(2, dim=1)
        c1_1, c1_2 = c1.chunk(2, dim=1)

        t2_1 = self.stage2_transformer1(t1_1)
        t2_2 = self.stage2_transformer2(t1_2)
        c2_1 = self.stage2_cnn1(c1_1)
        c2_2 = self.stage2_cnn2(c1_2)
        skip2_t1, skip2_t2 = t2_1, t2_2
        skip2_c1, skip2_c2 = c2_1, c2_2
        t2_1 = self.downsample2_t1(t2_1)
        c2_1 = self.downsample2_c1(c2_1)
        t2_2 = self.downsample2_t2(t2_2)
        c2_2 = self.downsample2_c2(c2_2)
        t3_1, t3_2 = t2_1.chunk(2, dim=1)
        t3_3, t3_4 = t2_2.chunk(2, dim=1)
        c3_1, c3_2 = c2_1.chunk(2, dim=1)
        c3_3, c3_4 = c2_2.chunk(2, dim=1)

        t3_1 = self.stage3_transformer1(t3_1)
        t3_2 = self.stage3_transformer2(t3_2)
        t3_3 = self.stage3_transformer3(t3_3)
        t3_4 = self.stage3_transformer4(t3_4)
        c3_1 = self.stage3_cnn1(c3_1)
        c3_2 = self.stage3_cnn2(c3_2)
        c3_3 = self.stage3_cnn3(c3_3)
        c3_4 = self.stage3_cnn4(c3_4)
        skip3_t1, skip3_t2, skip3_t3, skip3_t4 = t3_1, t3_2, t3_3, t3_4
        skip3_c1, skip3_c2, skip3_c3, skip3_c4 = c3_1, c3_2, c3_3, c3_4
        t3_1 = self.downsample3_t1(t3_1)
        t3_2 = self.downsample3_t2(t3_2)
        t3_3 = self.downsample3_t3(t3_3)
        t3_4 = self.downsample3_t4(t3_4)
        c3_1 = self.downsample3_c1(c3_1)
        c3_2 = self.downsample3_c2(c3_2)
        c3_3 = self.downsample3_c3(c3_3)
        c3_4 = self.downsample3_c4(c3_4)

        t4_1, t4_2 = t3_1.chunk(2, dim=1)
        t4_3, t4_4 = t3_2.chunk(2, dim=1)
        t4_5, t4_6 = t3_3.chunk(2, dim=1)
        t4_7, t4_8 = t3_4.chunk(2, dim=1)
        c4_1, c4_2 = c3_1.chunk(2, dim=1)
        c4_3, c4_4 = c3_2.chunk(2, dim=1)
        c4_5, c4_6 = c3_3.chunk(2, dim=1)
        c4_7, c4_8 = c3_4.chunk(2, dim=1)

        bt1 = self.bottleneck_transformer1(t4_1)
        bt2 = self.bottleneck_transformer2(t4_2)
        bt3 = self.bottleneck_transformer3(t4_3)
        bt4 = self.bottleneck_transformer4(t4_4)
        bt5 = self.bottleneck_transformer5(t4_5)
        bt6 = self.bottleneck_transformer6(t4_6)
        bt7 = self.bottleneck_transformer7(t4_7)
        bt8 = self.bottleneck_transformer8(t4_8)
        bc1 = self.bottleneck_cnn1(c4_1)
        bc2 = self.bottleneck_cnn2(c4_2)
        bc3 = self.bottleneck_cnn3(c4_3)
        bc4 = self.bottleneck_cnn4(c4_4)
        bc5 = self.bottleneck_cnn5(c4_5)
        bc6 = self.bottleneck_cnn6(c4_6)
        bc7 = self.bottleneck_cnn7(c4_7)
        bc8 = self.bottleneck_cnn8(c4_8)

        dt3_1 = concat_tensor(bt1, bt2)
        dt3_2 = concat_tensor(bt3, bt4)
        dt3_3 = concat_tensor(bt5, bt6)
        dt3_4 = concat_tensor(bt7, bt8)
        dc3_1 = concat_tensor(bc1, bc2)
        dc3_2 = concat_tensor(bc3, bc4)
        dc3_3 = concat_tensor(bc5, bc6)
        dc3_4 = concat_tensor(bc7, bc8)
        dt3_1 = self.upsample3_t1(dt3_1)
        dt3_2 = self.upsample3_t2(dt3_2)
        dt3_3 = self.upsample3_t3(dt3_3)
        dt3_4 = self.upsample3_t4(dt3_4)
        dc3_1 = self.upsample3_c1(dc3_1)
        dc3_2 = self.upsample3_c2(dc3_2)
        dc3_3 = self.upsample3_c3(dc3_3)
        dc3_4 = self.upsample3_c4(dc3_4)
        dt3_1 = dt3_1 + skip3_t1
        dt3_2 = dt3_2 + skip3_t2
        dt3_3 = dt3_3 + skip3_t3
        dt3_4 = dt3_4 + skip3_t4
        dc3_1 = dc3_1 + skip3_c1
        dc3_2 = dc3_2 + skip3_c2
        dc3_3 = dc3_3 + skip3_c3
        dc3_4 = dc3_4 + skip3_c4
        dt3_1 = self.dec3_transformer1(dt3_1)
        dt3_2 = self.dec3_transformer2(dt3_2)
        dt3_3 = self.dec3_transformer3(dt3_3)
        dt3_4 = self.dec3_transformer4(dt3_4)
        dc3_1 = self.dec3_cnn1(dc3_1)
        dc3_2 = self.dec3_cnn2(dc3_2)
        dc3_3 = self.dec3_cnn3(dc3_3)
        dc3_4 = self.dec3_cnn4(dc3_4)

        dt2_1 = concat_tensor(dt3_1, dt3_2)
        dt2_2 = concat_tensor(dt3_3, dt3_4)
        dc2_1 = concat_tensor(dc3_1, dc3_2)
        dc2_2 = concat_tensor(dc3_3, dc3_4)
        dt2_1 = self.upsample2_t1(dt2_1)
        dt2_2 = self.upsample2_t2(dt2_2)
        dc2_1 = self.upsample2_c1(dc2_1)
        dc2_2 = self.upsample2_c2(dc2_2)
        dt2_1 = dt2_1 + skip2_t1
        dt2_2 = dt2_2 + skip2_t2
        dc2_1 = dc2_1 + skip2_c1
        dc2_2 = dc2_2 + skip2_c2
        dt2_1 = self.dec2_transformer1(dt2_1)
        dt2_2 = self.dec2_transformer2(dt2_2)
        dc2_1 = self.dec2_cnn1(dc2_1)
        dc2_2 = self.dec2_cnn2(dc2_2)

        dt1 = concat_tensor(dt2_1, dt2_2)
        dc1 = concat_tensor(dc2_1, dc2_2)
        dt1 = self.upsample1_t1(dt1)
        dc1 = self.upsample1_c1(dc1)
        dt1 = dt1 + skip1_t
        dc1 = dc1 + skip1_c
        dt1 = self.dec1_transformer1(dt1)
        dc1 = self.dec1_cnn1(dc1)

        out = torch.cat([dt1, dc1], dim=1)
        output = self.output(out)
        return output[:, :, :H, :W]

    def check_image_size(self, x):
        _, _, h, w = x.size()
        mod_pad_h = (self.padder_size - h % self.padder_size) % self.padder_size
        mod_pad_w = (self.padder_size - w % self.padder_size) % self.padder_size
        x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h))
        return x


#######################################################################################
# 평가 유틸
#######################################################################################
def psnr(a, b, data_range=1.0):
    mse = torch.mean((a.double() - b.double()) ** 2).item()
    return float('inf') if mse == 0 else 10 * math.log10(data_range ** 2 / mse)


@torch.no_grad()
def compare_float_vs_fxp(model, x, cfg=None):
    """같은 입력으로 float / FXP16 추론 후
       - 블록별 SQNR(dB) : 각 TransformerBlock 출력 (float 경로 기준, 오차 누적 포함)
       - 최종 출력 PSNR(dB) : float 출력 대비 FXP 출력
       - 포화 통계 (FXP_STATS)
    를 반환한다. 모델의 원래 FXP 상태는 호출 후 복원된다."""
    prev = {n: m.fxp_cfg for n, m in model.transformer_blocks()}
    outs = {'float': {}, 'fxp': {}}
    hooks = []
    tag = {'k': 'float'}
    for n, m in model.transformer_blocks():
        hooks.append(m.register_forward_hook(
            lambda mod, inp, out, n=n: outs[tag['k']].__setitem__(n, out.detach().double().cpu())))
    try:
        model.set_fxp(False)
        y_f = model(x)
        tag['k'] = 'fxp'
        FXP_STATS.reset()
        model.set_fxp(True, cfg)
        y_q = model(x)
    finally:
        for h in hooks:
            h.remove()
        for n, m in model.transformer_blocks():
            m.fxp_cfg = prev[n]
    sqnr = {}
    for n in outs['float']:
        r, q = outs['float'][n], outs['fxp'][n]
        err = torch.sum((r - q) ** 2).item()
        sqnr[n] = float('inf') if err == 0 else 10 * math.log10(torch.sum(r ** 2).item() / err)
    return dict(out_float=y_f, out_fxp=y_q, psnr_float_vs_fxp=psnr(y_f, y_q),
                block_sqnr_db=sqnr, stats=FXP_STATS.report())


#######################################################################################
if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='HybridSplitNet float vs FXP16(RTL rev7) 비교')
    ap.add_argument('--ckpt', default='', help='체크포인트 경로 (없으면 랜덤 가중치 동작 확인)')
    ap.add_argument('--key', default='', help="체크포인트 내 state_dict 키 (예: 'params', 'state_dict')")
    ap.add_argument('--size', type=int, default=64)
    ap.add_argument('--temp_mode', default='block', choices=['block', 'rtl_const'])
    ap.add_argument('--exp_mode', default='rtl', choices=['rtl', 'float'])
    args = ap.parse_args()

    torch.manual_seed(0)
    net = HybridSplitNet().eval()
    if args.ckpt:
        sd = torch.load(args.ckpt, map_location='cpu')
        if args.key:
            sd = sd[args.key]
        net.load_state_dict(sd, strict=True)
    x = torch.rand(1, 3, args.size, args.size)
    cfg = FxpConfig(temp_mode=args.temp_mode, exp_mode=args.exp_mode)
    r = compare_float_vs_fxp(net, x, cfg)
    print('PSNR(float vs FXP16) = %.2f dB' % r['psnr_float_vs_fxp'])
    print('\n[block SQNR dB]')
    for n, v in r['block_sqnr_db'].items():
        print('  %-28s %7.2f' % (n, v))
    print('\n[saturation]')
    print(r['stats'])
