#!/usr/bin/env python3
"""Convert VoxLock weights (`voxlock_hf_model.safetensors` + STFT/iSTFT/Kaldi Fbank bases)
into a clean MLX-friendly safetensors archive (`assets/models/voxlock_mlx.safetensors`).
"""
import math
from pathlib import Path
import numpy as np
import onnx
from safetensors import safe_open
from safetensors.numpy import save_file

N_FFT = 512
HOP = 128
NF = 257
BAND_WIDTHS = [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
               6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 16, 16, 16, 16, 16, 64, 8]
NUM_HEADS = 2
D_MODEL = 128
D_HEAD = D_MODEL // NUM_HEADS  # 64


def load_onnx_inits(path: str) -> dict[str, np.ndarray]:
    m = onnx.load(path)
    return {t.name: onnx.numpy_helper.to_array(t).astype(np.float32) for t in m.graph.initializer}


def bn_scale_shift(bn_w: np.ndarray, bn_b: np.ndarray,
                   bn_mean: np.ndarray, bn_var: np.ndarray, eps: float = 1e-5):
    """Compute affine (scale, shift) for eval-mode BatchNorm1d: y = x * scale + shift."""
    scale = (bn_w / np.sqrt(bn_var + eps)).astype(np.float32)
    shift = (bn_b - bn_mean * scale).astype(np.float32)
    return scale, shift


def main():
    root = Path(__file__).resolve().parent.parent
    hf_path = root / "assets/models/voxlock_hf_model.safetensors"
    enroll_onnx = root / "assets/models/sherpa-onnx-voxlock/enroll.onnx"
    out_path = root / "assets/models/voxlock_mlx.safetensors"

    hf = {}
    with safe_open(str(hf_path), framework="numpy") as f:
        for k in f.keys():
            hf[k] = f.get_tensor(k).astype(np.float32)

    en_inits = load_onnx_inits(str(enroll_onnx))
    out: dict[str, np.ndarray] = {}

    # 1. STFT / iSTFT / Kaldi Fbank constants
    stft_w = en_inits["stft.w"]  # (514, 1, 512)
    out["stft.w"] = np.transpose(stft_w, (0, 2, 1)).copy()  # (514, 512, 1)

    k = np.arange(NF, dtype=np.float64)[:, None]
    n = np.arange(N_FFT, dtype=np.float64)[None, :]
    c = np.full((NF, 1), 2.0, dtype=np.float64)
    c[0, 0] = 1.0
    c[-1, 0] = 1.0
    ang = 2.0 * math.pi * k * n / N_FFT
    w = (0.5 - 0.5 * np.cos(2.0 * math.pi * np.arange(N_FFT, dtype=np.float64) / N_FFT))[None, :]
    br = (c * np.cos(ang) / N_FFT * w).astype(np.float32)
    bi = (-c * np.sin(ang) / N_FFT * w).astype(np.float32)
    bi[0, :] = 0.0
    bi[-1, :] = 0.0
    out["istft.br"] = br
    out["istft.bi"] = bi
    out["hann_sq"] = (w[0] ** 2).astype(np.float32)

    out["fbank.cr"] = en_inits["fbank.cr"]  # (400, 257)
    out["fbank.ci"] = en_inits["fbank.ci"]  # (400, 257)
    out["fbank.mel"] = en_inits["fbank.mel"]  # (257, 80)

    # 2. ECAPA-TDNN frame-level encoder (Conv1d -> ReLU -> eval BatchNorm1d)
    pfx = "spk_ft.context.encoder.spk_model"
    out["ecapa.layer1.w"] = np.transpose(hf[f"{pfx}.layer1.conv.weight"], (0, 2, 1)).copy()
    out["ecapa.layer1.b"] = hf[f"{pfx}.layer1.conv.bias"]
    out["ecapa.layer1.bn_s"], out["ecapa.layer1.bn_t"] = bn_scale_shift(
        hf[f"{pfx}.layer1.bn.weight"], hf[f"{pfx}.layer1.bn.bias"],
        hf[f"{pfx}.layer1.bn.running_mean"], hf[f"{pfx}.layer1.bn.running_var"],
    )

    for L in (2, 3, 4):
        lp = f"{pfx}.layer{L}.se_res2block"
        out[f"ecapa.layer{L}.c0.w"] = np.transpose(hf[f"{lp}.0.conv.weight"], (0, 2, 1)).copy()
        out[f"ecapa.layer{L}.c0.b"] = hf[f"{lp}.0.conv.bias"]
        out[f"ecapa.layer{L}.c0.bn_s"], out[f"ecapa.layer{L}.c0.bn_t"] = bn_scale_shift(
            hf[f"{lp}.0.bn.weight"], hf[f"{lp}.0.bn.bias"],
            hf[f"{lp}.0.bn.running_mean"], hf[f"{lp}.0.bn.running_var"],
        )

        for idx in range(7):
            out[f"ecapa.layer{L}.r{idx}.w"] = np.transpose(hf[f"{lp}.1.convs.{idx}.weight"], (0, 2, 1)).copy()
            out[f"ecapa.layer{L}.r{idx}.b"] = hf[f"{lp}.1.convs.{idx}.bias"]
            out[f"ecapa.layer{L}.r{idx}.bn_s"], out[f"ecapa.layer{L}.r{idx}.bn_t"] = bn_scale_shift(
                hf[f"{lp}.1.bns.{idx}.weight"], hf[f"{lp}.1.bns.{idx}.bias"],
                hf[f"{lp}.1.bns.{idx}.running_mean"], hf[f"{lp}.1.bns.{idx}.running_var"],
            )

        out[f"ecapa.layer{L}.c2.w"] = np.transpose(hf[f"{lp}.2.conv.weight"], (0, 2, 1)).copy()
        out[f"ecapa.layer{L}.c2.b"] = hf[f"{lp}.2.conv.bias"]
        out[f"ecapa.layer{L}.c2.bn_s"], out[f"ecapa.layer{L}.c2.bn_t"] = bn_scale_shift(
            hf[f"{lp}.2.bn.weight"], hf[f"{lp}.2.bn.bias"],
            hf[f"{lp}.2.bn.running_mean"], hf[f"{lp}.2.bn.running_var"],
        )

        out[f"ecapa.layer{L}.se1.w"] = hf[f"{lp}.3.linear1.weight"]
        out[f"ecapa.layer{L}.se1.b"] = hf[f"{lp}.3.linear1.bias"]
        out[f"ecapa.layer{L}.se2.w"] = hf[f"{lp}.3.linear2.weight"]
        out[f"ecapa.layer{L}.se2.b"] = hf[f"{lp}.3.linear2.bias"]

    # 3. Context attention fusion (CrossFuse + SpeakerFuseLayer multiply)
    af = "spk_ft.context.attenFuse"
    out["fuse.lw"] = np.stack([hf[f"{af}.Linear.{i}.weight"] for i in range(32)], axis=0)
    out["fuse.lb"] = np.stack([hf[f"{af}.Linear.{i}.bias"] for i in range(32)], axis=0)

    in_proj_w = hf[f"{af}.multihead_attn.in_proj_weight"]
    in_proj_b = hf[f"{af}.multihead_attn.in_proj_bias"]
    out["fuse.wq"] = (in_proj_w[:D_MODEL] / math.sqrt(D_HEAD)).astype(np.float32)
    out["fuse.bq"] = (in_proj_b[:D_MODEL] / math.sqrt(D_HEAD)).astype(np.float32)
    out["fuse.wkv"] = in_proj_w[D_MODEL:]
    out["fuse.bkv"] = in_proj_b[D_MODEL:]

    mha_out_w = hf[f"{af}.multihead_attn.out_proj.weight"]
    mha_out_b = hf[f"{af}.multihead_attn.out_proj.bias"]
    fc_w = hf["spk_ft.context.fusionLayer.fc.linear.weight"]
    fc_b = hf["spk_ft.context.fusionLayer.fc.linear.bias"]
    out["fuse.wo"] = (fc_w @ mha_out_w).astype(np.float32)
    out["fuse.bo"] = (fc_w @ mha_out_b + fc_b).astype(np.float32)

    # 4. BandSplit / SubbandNorm grouped weights
    groups = []
    i = 0
    while i < len(BAND_WIDTHS):
        n = 1
        while i + n < len(BAND_WIDTHS) and BAND_WIDTHS[i + n] == BAND_WIDTHS[i]:
            n += 1
        groups.append((i, n, BAND_WIDTHS[i]))
        i += n

    for g, (start_i, n, bw) in enumerate(groups):
        out[f"in.g{g}"] = np.stack([hf[f"sep_model.subband_norm.BN.{j}.0.weight"] for j in range(start_i, start_i + n)], axis=0)
        out[f"in.b{g}"] = np.stack([hf[f"sep_model.subband_norm.BN.{j}.0.bias"] for j in range(start_i, start_i + n)], axis=0)
        out[f"in.w{g}"] = np.stack([hf[f"sep_model.subband_norm.BN.{j}.1.weight"][:, :, 0] for j in range(start_i, start_i + n)], axis=0)
        out[f"in.c{g}"] = np.stack([hf[f"sep_model.subband_norm.BN.{j}.1.bias"] for j in range(start_i, start_i + n)], axis=0)

    # 5. BSRNN Separator (6 layers)
    for j in range(6):
        sp = f"sep_model.separator.separation.{j}"
        out[f"sep.{j}.rnn.norm.w"] = hf[f"{sp}.band_rnn.norm.weight"]
        out[f"sep.{j}.rnn.norm.b"] = hf[f"{sp}.band_rnn.norm.bias"]
        out[f"sep.{j}.rnn.wx"] = hf[f"{sp}.band_rnn.rnn.weight_ih_l0"]
        out[f"sep.{j}.rnn.wh"] = hf[f"{sp}.band_rnn.rnn.weight_hh_l0"]
        out[f"sep.{j}.rnn.b"] = (hf[f"{sp}.band_rnn.rnn.bias_ih_l0"] + hf[f"{sp}.band_rnn.rnn.bias_hh_l0"]).astype(np.float32)
        out[f"sep.{j}.rnn.proj.w"] = hf[f"{sp}.band_rnn.proj.weight"]
        out[f"sep.{j}.rnn.proj.b"] = hf[f"{sp}.band_rnn.proj.bias"]

        out[f"sep.{j}.comm.norm.w"] = hf[f"{sp}.band_comm.norm.weight"]
        out[f"sep.{j}.comm.norm.b"] = hf[f"{sp}.band_comm.norm.bias"]
        out[f"sep.{j}.comm.fwd.wx"] = hf[f"{sp}.band_comm.rnn.weight_ih_l0"]
        out[f"sep.{j}.comm.fwd.wh"] = hf[f"{sp}.band_comm.rnn.weight_hh_l0"]
        out[f"sep.{j}.comm.fwd.b"] = (hf[f"{sp}.band_comm.rnn.bias_ih_l0"] + hf[f"{sp}.band_comm.rnn.bias_hh_l0"]).astype(np.float32)
        out[f"sep.{j}.comm.bwd.wx"] = hf[f"{sp}.band_comm.rnn.weight_ih_l0_reverse"]
        out[f"sep.{j}.comm.bwd.wh"] = hf[f"{sp}.band_comm.rnn.weight_hh_l0_reverse"]
        out[f"sep.{j}.comm.bwd.b"] = (hf[f"{sp}.band_comm.rnn.bias_ih_l0_reverse"] + hf[f"{sp}.band_comm.rnn.bias_hh_l0_reverse"]).astype(np.float32)
        out[f"sep.{j}.comm.proj.w"] = hf[f"{sp}.band_comm.proj.weight"]
        out[f"sep.{j}.comm.proj.b"] = hf[f"{sp}.band_comm.proj.bias"]

    # 6. BandMasker weights
    mk = "sep_model.band_masker.mask"
    out["mk.g"] = np.stack([hf[f"{mk}.{j}.0.weight"] for j in range(32)], axis=0)
    out["mk.b"] = np.stack([hf[f"{mk}.{j}.0.bias"] for j in range(32)], axis=0)
    for L in (1, 3):
        out[f"mk.w{L}"] = np.stack([hf[f"{mk}.{j}.{L}.weight"][:, :, 0] for j in range(32)], axis=0)
        out[f"mk.c{L}"] = np.stack([hf[f"{mk}.{j}.{L}.bias"] for j in range(32)], axis=0)
    for g, (start_i, n, bw) in enumerate(groups):
        out[f"mk.w5_{g}"] = np.stack([hf[f"{mk}.{j}.5.weight"][:, :, 0] for j in range(start_i, start_i + n)], axis=0)
        out[f"mk.c5_{g}"] = np.stack([hf[f"{mk}.{j}.5.bias"] for j in range(start_i, start_i + n)], axis=0)

    save_file(out, str(out_path))
    print(f"Exported {len(out)} tensors to {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
