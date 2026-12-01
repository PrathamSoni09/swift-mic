#!/usr/bin/env python3
"""Verify exact numerical parity between `voxlock_mlx.safetensors` math and
`sherpa-onnx-voxlock/{enroll.onnx, chunk.onnx}` before implementing in mlx-swift.
"""
import numpy as np
import onnxruntime as ort
from safetensors import safe_open

BAND_WIDTHS = [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
               6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 16, 16, 16, 16, 16, 64, 8]


def conv1d_np(x_b_t_c, w_o_k_i, b_o, stride=1, padding=0, dilation=1):
    B, T, C = x_b_t_c.shape
    O, K, I = w_o_k_i.shape
    if padding > 0:
        x_b_t_c = np.pad(x_b_t_c, ((0, 0), (padding, padding), (0, 0)))
    T_out = (x_b_t_c.shape[1] - dilation * (K - 1) - 1) // stride + 1
    out = np.zeros((B, T_out, O), dtype=np.float32)
    w_flat = w_o_k_i.reshape(O, K * I)
    for t in range(T_out):
        s = t * stride
        patches = x_b_t_c[:, s:s + dilation * K:dilation, :].reshape(B, K * I)
        out[:, t, :] = patches @ w_flat.T + b_o
    return out


def conv_relu_bn(x, w, b, bn_s, bn_t, padding=0, dilation=1):
    y = np.maximum(0.0, conv1d_np(x, w, b, padding=padding, dilation=dilation))
    return y * bn_s[None, None, :] + bn_t[None, None, :]


def se_res2block_np(x, w, layer, dilation):
    h = conv_relu_bn(x, w[f"ecapa.layer{layer}.c0.w"], w[f"ecapa.layer{layer}.c0.b"],
                     w[f"ecapa.layer{layer}.c0.bn_s"], w[f"ecapa.layer{layer}.c0.bn_t"])
    chunks = np.split(h, 8, axis=-1)
    outs = []
    for i in range(7):
        inp = chunks[i] if i == 0 else chunks[i] + outs[-1]
        y = conv_relu_bn(inp, w[f"ecapa.layer{layer}.r{i}.w"], w[f"ecapa.layer{layer}.r{i}.b"],
                         w[f"ecapa.layer{layer}.r{i}.bn_s"], w[f"ecapa.layer{layer}.r{i}.bn_t"],
                         padding=dilation, dilation=dilation)
        outs.append(y)
    outs.append(chunks[7])
    cat = np.concatenate(outs, axis=-1)
    y = conv_relu_bn(cat, w[f"ecapa.layer{layer}.c2.w"], w[f"ecapa.layer{layer}.c2.b"],
                     w[f"ecapa.layer{layer}.c2.bn_s"], w[f"ecapa.layer{layer}.c2.bn_t"])
    s = y.mean(axis=1)
    s = np.maximum(0.0, s @ w[f"ecapa.layer{layer}.se1.w"].T + w[f"ecapa.layer{layer}.se1.b"])
    s = 1.0 / (1.0 + np.exp(-(s @ w[f"ecapa.layer{layer}.se2.w"].T + w[f"ecapa.layer{layer}.se2.b"])))
    return x + y * s[:, None, :]


def run_enroll_ref(w, wav_1_t):
    x_pad = np.pad(wav_1_t, ((0, 0), (256, 256)), mode="reflect")
    stft_out = conv1d_np(x_pad[:, :, None], w["stft.w"], np.zeros(514, np.float32), stride=128)
    re, im = stft_out[:, :, :257].transpose(0, 2, 1), stft_out[:, :, 257:].transpose(0, 2, 1)
    mag = np.sqrt(re ** 2 + im ** 2)

    T = wav_1_t.shape[1]
    M = (T - 400) // 160 + 1
    frames = np.lib.stride_tricks.as_strided(
        wav_1_t[0] * 32768.0, shape=(M, 400), strides=(160 * 4, 4)
    ).copy()
    frames = frames - frames.mean(axis=-1, keepdims=True)
    prev = np.concatenate([frames[:, :1], frames[:, :-1]], axis=-1)
    frames = frames - 0.97 * prev
    p = (frames @ w["fbank.cr"]) ** 2 + (frames @ w["fbank.ci"]) ** 2
    m = np.log(np.maximum(p @ w["fbank.mel"], np.finfo(np.float32).eps))
    fb = (m - m.mean(axis=0, keepdims=True))[None, :, :]

    x1 = conv_relu_bn(fb, w["ecapa.layer1.w"], w["ecapa.layer1.b"], w["ecapa.layer1.bn_s"], w["ecapa.layer1.bn_t"], padding=2)
    x2 = se_res2block_np(x1, w, 2, dilation=2)
    x3 = se_res2block_np(x2, w, 3, dilation=3)
    x4 = se_res2block_np(x3, w, 4, dilation=4)
    return mag, x4.transpose(0, 2, 1)


def lstm_np(x_b_t_d, wx, wh, b, h0=None, c0=None):
    # x: (B, T, D), wx: (4H, D), wh: (4H, H), b: (4H,)
    B, T, D = x_b_t_d.shape
    H = wh.shape[1]
    h = np.zeros((B, H), np.float32) if h0 is None else h0.copy()
    c = np.zeros((B, H), np.float32) if c0 is None else c0.copy()
    out = np.zeros((B, T, H), np.float32)
    proj = x_b_t_d @ wx.T + b[None, None, :]
    sig = lambda z: 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))
    for t in range(T):
        ifgo = proj[:, t, :] + h @ wh.T
        i, f, g, o = np.split(ifgo, 4, axis=-1)
        c = sig(f) * c + sig(i) * np.tanh(g)
        h = sig(o) * np.tanh(c)
        out[:, t, :] = h
    return out, h, c


def run_chunk_ref(w, wav_1_s, enr_mag, ctx, h_in, c_in):
    stft_out = conv1d_np(wav_1_s[:, :, None], w["stft.w"], np.zeros(514, np.float32), stride=128)
    re = stft_out[:, :, :257].transpose(0, 2, 1)  # (1, 257, K)
    im = stft_out[:, :, 257:].transpose(0, 2, 1)
    mag = np.sqrt(re ** 2 + im ** 2)

    # TFMap
    en_n = enr_mag[0] / (np.linalg.norm(enr_mag[0], axis=0, keepdims=True) + 1e-12)  # (257, Fe)
    mix_n = mag[0].T / (np.linalg.norm(mag[0].T, axis=1, keepdims=True) + 1e-12)      # (K, 257)
    att = mix_n @ en_n
    att = np.exp(att - att.max(axis=-1, keepdims=True))
    att = att / att.sum(axis=-1, keepdims=True)
    tf = (att @ en_n.T).T  # (257, K)
    tf = tf / (np.linalg.norm(tf, axis=0, keepdims=True) + 1e-12)
    tf_map = np.sum(mag[0] * tf, axis=0, keepdims=True) * tf  # (257, K)

    spec = np.stack([re[0], im[0], tf_map], axis=0)  # (3, 257, K)
    K = spec.shape[-1]

    # BandSplit + SubbandNorm
    groups = []
    i, f = 0, 0
    while i < 32:
        n = 1
        while i + n < 32 and BAND_WIDTHS[i + n] == BAND_WIDTHS[i]:
            n += 1
        groups.append((i, n, BAND_WIDTHS[i], f))
        f += n * BAND_WIDTHS[i]
        i += n

    feats = []
    in_eps = np.finfo(np.float32).eps
    for g, (start_i, n, bw, f0) in enumerate(groups):
        x = spec[:, f0:f0 + n * bw, :].reshape(3, n, bw, K).transpose(1, 0, 2, 3).reshape(n, 3 * bw, K)
        mu = x.mean(axis=1, keepdims=True)
        var = ((x - mu) ** 2).mean(axis=1, keepdims=True)
        x = (x - mu) / np.sqrt(var + in_eps) * w[f"in.g{g}"][:, :, None] + w[f"in.b{g}"][:, :, None]
        feats.append(w[f"in.w{g}"] @ x + w[f"in.c{g}"][:, :, None])
    feat = np.concatenate(feats, axis=0)  # (32, 128, K)

    # CrossFuse + multiply
    e = ctx[0].T  # (Fc, 512)
    kv = (np.matmul(e[None, :, :], w["fuse.lw"].transpose(0, 2, 1)) + w["fuse.lb"][:, None, :]) @ w["fuse.wkv"].T + w["fuse.bkv"]
    k_h, v_h = kv[..., :128], kv[..., 128:]
    k_h = k_h.reshape(32, -1, 2, 64).transpose(0, 2, 3, 1)  # (32, 2, 64, Fc)
    v_h = v_h.reshape(32, -1, 2, 64).transpose(0, 2, 1, 3)  # (32, 2, Fc, 64)
    q_h = (feat.transpose(0, 2, 1) @ w["fuse.wq"].T + w["fuse.bq"]).reshape(32, K, 2, 64).transpose(0, 2, 1, 3)
    sc = q_h @ k_h
    sc = np.exp(sc - sc.max(axis=-1, keepdims=True))
    sc = sc / sc.sum(axis=-1, keepdims=True)
    a = (sc @ v_h).transpose(0, 2, 1, 3).reshape(32, K, 128)
    feat = feat * (a @ w["fuse.wo"].T + w["fuse.bo"]).transpose(0, 2, 1)  # (32, 128, K)

    # 6 BSRNN blocks
    x = feat  # (32, 128, K)
    hs_out, cs_out = [], []
    eps_ln = 1e-5
    for j in range(6):
        # band_rnn: cLN over dim 1 of (32, 128, K)
        mu = x.mean(axis=1, keepdims=True)
        var = ((x - mu) ** 2).mean(axis=1, keepdims=True)
        xn = ((x - mu) / np.sqrt(var + eps_ln) * w[f"sep.{j}.rnn.norm.w"][None, :, None] + w[f"sep.{j}.rnn.norm.b"][None, :, None])
        o, hj, cj = lstm_np(xn.transpose(0, 2, 1), w[f"sep.{j}.rnn.wx"], w[f"sep.{j}.rnn.wh"], w[f"sep.{j}.rnn.b"], h_in[j], c_in[j])
        hs_out.append(hj); cs_out.append(cj)
        o = o @ w[f"sep.{j}.rnn.proj.w"].T + w[f"sep.{j}.rnn.proj.b"]
        band = x + o.transpose(0, 2, 1)  # (32, 128, K)

        # band_comm: GroupNorm(1, 128) across (128, 32) per time step K
        bc = band.transpose(2, 1, 0)  # (K, 128, 32)
        mu = bc.mean(axis=(1, 2), keepdims=True)
        var = ((bc - mu) ** 2).mean(axis=(1, 2), keepdims=True)
        bcn = (bc - mu) / np.sqrt(var + eps_ln) * w[f"sep.{j}.comm.norm.w"][None, :, None] + w[f"sep.{j}.comm.norm.b"][None, :, None]
        seq = bcn.transpose(0, 2, 1)  # (K, 32, 128)
        o_f, _, _ = lstm_np(seq, w[f"sep.{j}.comm.fwd.wx"], w[f"sep.{j}.comm.fwd.wh"], w[f"sep.{j}.comm.fwd.b"])
        o_b, _, _ = lstm_np(seq[:, ::-1, :], w[f"sep.{j}.comm.bwd.wx"], w[f"sep.{j}.comm.bwd.wh"], w[f"sep.{j}.comm.bwd.b"])
        o_bi = np.concatenate([o_f, o_b[:, ::-1, :]], axis=-1)
        o_p = (o_bi @ w[f"sep.{j}.comm.proj.w"].T + w[f"sep.{j}.comm.proj.b"]).transpose(0, 2, 1)  # (K, 128, 32)
        x = (bc + o_p).transpose(2, 1, 0)  # (32, 128, K)

    # BandMasker
    mu = x.mean(axis=1, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=1, keepdims=True)
    y = (x - mu) / np.sqrt(var + eps_ln) * w["mk.g"][:, :, None] + w["mk.b"][:, :, None]
    y = np.tanh(w["mk.w1"] @ y + w["mk.c1"][:, :, None])
    y = np.tanh(w["mk.w3"] @ y + w["mk.c3"][:, :, None])
    er, ei = [], []
    for g, (start_i, n, bw, f0) in enumerate(groups):
        o = (w[f"mk.w5_{g}"] @ y[start_i:start_i + n] + w[f"mk.c5_{g}"][:, :, None]).reshape(n, 2, 2, bw, K)
        m = o[:, 0] * (1.0 / (1.0 + np.exp(-np.clip(o[:, 1], -60, 60))))
        sr = re[0, f0:f0 + n * bw, :].reshape(n, bw, K)
        si = im[0, f0:f0 + n * bw, :].reshape(n, bw, K)
        er.append((sr * m[:, 0] - si * m[:, 1]).reshape(n * bw, K))
        ei.append((sr * m[:, 1] + si * m[:, 0]).reshape(n * bw, K))
    est_r = np.concatenate(er, axis=0)  # (257, K)
    est_i = np.concatenate(ei, axis=0)
    frames = est_r.T @ w["istft.br"] + est_i.T @ w["istft.bi"]  # (K, 512)
    return frames[None, :, :], np.stack(hs_out), np.stack(cs_out)


def main():
    with safe_open("assets/models/voxlock_mlx.safetensors", framework="numpy") as f:
        w = {k: f.get_tensor(k) for k in f.keys()}

    rng = np.random.default_rng(0)
    enr_wav = rng.normal(0, 0.1, size=(1, 48000)).astype(np.float32)
    chunk_wav = rng.normal(0, 0.1, size=(1, 3 * 128 + 384)).astype(np.float32)
    h0 = np.zeros((6, 32, 256), np.float32)
    c0 = np.zeros((6, 32, 256), np.float32)

    sess_en = ort.InferenceSession("assets/models/sherpa-onnx-voxlock/enroll.onnx", providers=["CPUExecutionProvider"])
    ort_mag, ort_ctx = sess_en.run(None, {"enroll": enr_wav})
    ref_mag, ref_ctx = run_enroll_ref(w, enr_wav)

    print("Enroll mag max abs diff:", np.max(np.abs(ort_mag - ref_mag)))
    print("Enroll ctx max abs diff:", np.max(np.abs(ort_ctx - ref_ctx)))

    sess_ch = ort.InferenceSession("assets/models/sherpa-onnx-voxlock/chunk.onnx", providers=["CPUExecutionProvider"])
    ort_fr, ort_h, ort_c = sess_ch.run(None, {"wav": chunk_wav, "enroll_mag": ort_mag, "context": ort_ctx, "h": h0, "c": c0})
    ref_fr, ref_h, ref_c = run_chunk_ref(w, chunk_wav, ref_mag, ref_ctx, h0, c0)

    print("Chunk frames max abs diff:", np.max(np.abs(ort_fr - ref_fr)))
    print("Chunk h_out max abs diff: ", np.max(np.abs(ort_h - ref_h)))
    print("Chunk c_out max abs diff: ", np.max(np.abs(ort_c - ref_c)))


if __name__ == "__main__":
    main()
