import Foundation
import MLX

public enum VoxLockMLXError: Error, CustomStringConvertible {
    case missingWeight(String)
    case sampleTooShort(seconds: Double)

    public var description: String {
        switch self {
        case .missingWeight(let key): return "Missing weight tensor: \(key)"
        case .sampleTooShort(let sec): return String(format: "Voice sample must be >= 3.0s, got %.2fs", sec)
        }
    }
}

private struct BandGroup {
    let startBand: Int
    let count: Int
    let bandwidth: Int
    let startFreq: Int
}

/// Pure MLX-Swift port of VoxLock (Causal BSRNN + TFMap + CrossFuse + ECAPA-TDNN).
public final class VoxLockMLXModel {
    public static let sampleRate = 16_000
    public static let nFFT = 512
    public static let hopLength = 128
    public static let nFreqs = 257
    public static let padSamples = 256
    public static let overlapSamples = 384 // nFFT - hopLength
    public static let nBands = 32
    public static let featureDim = 128
    public static let hiddenSize = 256
    public static let numLayers = 6
    public static let numHeads = 2
    public static let headDim = 64
    public static let outputGain: Float = -0.5

    static let bandWidths = [
        3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
        6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 16, 16, 16, 16, 16, 64, 8
    ]

    let device: Device
    let weights: [String: MLXArray]
    let hannSq: [Float]
    fileprivate let groups: [BandGroup]

    // Pre-unpacked frequent tensors
    let stftW: MLXArray
    let istftBr: MLXArray
    let istftBi: MLXArray
    let fbankCr: MLXArray
    let fbankCi: MLXArray
    let fbankMel: MLXArray

    let fuseLw: MLXArray
    let fuseLb: MLXArray
    let fuseWq: MLXArray
    let fuseBq: MLXArray
    let fuseWkv: MLXArray
    let fuseBkv: MLXArray
    let fuseWo: MLXArray
    let fuseBo: MLXArray

    let mkG: MLXArray
    let mkB: MLXArray
    let mkW1: MLXArray
    let mkC1: MLXArray
    let mkW3: MLXArray
    let mkC3: MLXArray

    public init(safetensorsPath: String, device: Device = .gpu) throws {
        self.device = device
        let url = URL(fileURLWithPath: safetensorsPath)
        let loaded = try MLX.loadArrays(url: url, stream: .cpu)
        self.weights = loaded

        func req(_ k: String) throws -> MLXArray {
            guard let a = loaded[k] else { throw VoxLockMLXError.missingWeight(k) }
            return a
        }

        self.stftW = try req("stft.w")
        self.istftBr = try req("istft.br")
        self.istftBi = try req("istft.bi")
        self.fbankCr = try req("fbank.cr")
        self.fbankCi = try req("fbank.ci")
        self.fbankMel = try req("fbank.mel")

        self.fuseLw = try req("fuse.lw")
        self.fuseLb = try req("fuse.lb")
        self.fuseWq = try req("fuse.wq")
        self.fuseBq = try req("fuse.bq")
        self.fuseWkv = try req("fuse.wkv")
        self.fuseBkv = try req("fuse.bkv")
        self.fuseWo = try req("fuse.wo")
        self.fuseBo = try req("fuse.bo")

        self.mkG = try req("mk.g")
        self.mkB = try req("mk.b")
        self.mkW1 = try req("mk.w1")
        self.mkC1 = try req("mk.c1")
        self.mkW3 = try req("mk.w3")
        self.mkC3 = try req("mk.c3")

        let hannArr = try req("hann_sq")
        eval(hannArr)
        self.hannSq = hannArr.asArray(Float.self)

        var builtGroups: [BandGroup] = []
        var i = 0
        var f = 0
        while i < Self.bandWidths.count {
            var n = 1
            while i + n < Self.bandWidths.count && Self.bandWidths[i + n] == Self.bandWidths[i] {
                n += 1
            }
            let bw = Self.bandWidths[i]
            builtGroups.append(BandGroup(startBand: i, count: n, bandwidth: bw, startFreq: f))
            i += n
            f += n * bw
        }
        self.groups = builtGroups
    }

    func w(_ key: String) -> MLXArray {
        weights[key]!
    }

    /// Selects the loudest 3 seconds within the first 30 seconds of a 16 kHz voice sample.
    public static func fitVoiceSample(_ samples: [Float]) throws -> [Float] {
        let targetLen = 3 * sampleRate
        guard samples.count >= targetLen else {
            throw VoxLockMLXError.sampleTooShort(seconds: Double(samples.count) / Double(sampleRate))
        }
        if samples.count == targetLen { return samples }

        let searchSamples = min(samples.count, 30 * sampleRate)
        let frameLen = sampleRate / 100 // 160 samples = 10 ms
        let numFrames = searchSamples / frameLen
        let winFrames = 3 * 100
        if numFrames <= winFrames {
            return Array(samples[0..<targetLen])
        }

        var energies = [Double](repeating: 0, count: numFrames)
        for fr in 0..<numFrames {
            let base = fr * frameLen
            var sum = 0.0
            for j in 0..<frameLen {
                let v = Double(samples[base + j])
                sum += v * v
            }
            energies[fr] = sum / Double(frameLen)
        }

        var winSum = 0.0
        for fr in 0..<winFrames { winSum += energies[fr] }
        var bestSum = winSum
        var bestIdx = 0
        let maxStart = min(numFrames - winFrames, (searchSamples - targetLen) / frameLen)
        if maxStart >= 1 {
            for fr in 1...maxStart {
                winSum += energies[fr + winFrames - 1] - energies[fr - 1]
                if winSum > bestSum {
                    bestSum = winSum
                    bestIdx = fr
                }
            }
        }
        let startSample = bestIdx * frameLen
        return Array(samples[startSample..<(startSample + targetLen)])
    }

    /// Runs Enroll once on a 3s (48000 samples @ 16 kHz) voice sample,
    /// returning precomputed (enrollN, k, v) on `device`.
    public func enroll(voiceSample16k: [Float]) throws -> EnrolledVoice {
        let fitted = try Self.fitVoiceSample(voiceSample16k)
        return Device.withDefaultDevice(device) {
            // 1. Reflect-pad 256 samples on both sides for STFT
            var padded = [Float](repeating: 0, count: fitted.count + 512)
            for i in 0..<256 {
                padded[i] = fitted[256 - i]
            }
            for i in 0..<fitted.count {
                padded[256 + i] = fitted[i]
            }
            for i in 0..<256 {
                padded[256 + fitted.count + i] = fitted[fitted.count - 2 - i]
            }
            let xPad = MLXArray(padded, [1, padded.count, 1])
            let stftOut = conv1d(xPad, stftW, stride: Self.hopLength) // [1, Fe, 514]
            let re = stftOut[0..., 0..., 0..<Self.nFreqs].transposed(0, 2, 1) // [1, 257, Fe]
            let im = stftOut[0..., 0..., Self.nFreqs...].transposed(0, 2, 1)
            let mag = sqrt(re * re + im * im)[0] // [257, Fe]
            let magNorm = sqrt(sum(mag * mag, axis: 0, keepDims: true)) + Float(1e-12)
            let enrollN = mag / magNorm // [257, Fe]

            // 2. Kaldi Fbank (400-sample window, 160 hop, x32768, preemphasis 0.97, CMN)
            let frameLen = 400
            let hop = 160
            let numFrames = (fitted.count - frameLen) / hop + 1
            var rawFrames = [Float](repeating: 0, count: numFrames * frameLen)
            for m in 0..<numFrames {
                let s = m * hop
                var mean: Float = 0
                for j in 0..<frameLen {
                    mean += fitted[s + j] * 32768.0
                }
                mean /= Float(frameLen)
                var prev: Float = (fitted[s] * 32768.0) - mean
                rawFrames[m * frameLen] = prev - 0.97 * prev
                for j in 1..<frameLen {
                    let cur = (fitted[s + j] * 32768.0) - mean
                    rawFrames[m * frameLen + j] = cur - 0.97 * prev
                    prev = cur
                }
            }
            let framesArr = MLXArray(rawFrames, [numFrames, frameLen])
            let realPart = matmul(framesArr, fbankCr)
            let imagPart = matmul(framesArr, fbankCi)
            let power = realPart * realPart + imagPart * imagPart
            let mel = log(maximum(matmul(power, fbankMel), Float.leastNormalMagnitude))
            let fb = (mel - mean(mel, axis: 0, keepDims: true)).expandedDimensions(axis: 0) // [1, M, 80]

            // 3. ECAPA-TDNN frame-level feature extractor
            func runConvReluBN(_ x: MLXArray, _ prefix: String, padding: Int = 0, dilation: Int = 1) -> MLXArray {
                let c = conv1d(x, w("\(prefix).w"), padding: padding, dilation: dilation) + w("\(prefix).b")
                let r = maximum(c, Float(0))
                return r * w("\(prefix).bn_s") + w("\(prefix).bn_t")
            }

            func seRes2Block(_ x: MLXArray, layer: Int, dilation: Int) -> MLXArray {
                let p = "ecapa.layer\(layer)"
                let h = runConvReluBN(x, "\(p).c0")
                let splits = split(h, parts: 8, axis: -1)
                var outs: [MLXArray] = []
                outs.reserveCapacity(8)
                for idx in 0..<7 {
                    let inp = idx == 0 ? splits[0] : (splits[idx] + outs[idx - 1])
                    outs.append(runConvReluBN(inp, "\(p).r\(idx)", padding: dilation, dilation: dilation))
                }
                outs.append(splits[7])
                let cat = concatenated(outs, axis: -1)
                let y = runConvReluBN(cat, "\(p).c2")
                let s0 = mean(y, axis: 1) // [1, 512]
                let s1 = maximum(addMM(w("\(p).se1.b"), s0, w("\(p).se1.w").T), Float(0))
                let s2 = sigmoid(addMM(w("\(p).se2.b"), s1, w("\(p).se2.w").T)) // [1, 512]
                return x + y * s2.expandedDimensions(axis: 1)
            }

            let x1 = runConvReluBN(fb, "ecapa.layer1", padding: 2)
            let x2 = seRes2Block(x1, layer: 2, dilation: 2)
            let x3 = seRes2Block(x2, layer: 3, dilation: 3)
            let x4 = seRes2Block(x3, layer: 4, dilation: 4) // [1, Fc, 512]

            // 4. Precompute CrossFuse keys & values across all 32 bands
            let e = x4[0] // [Fc, 512]
            let proj = matmul(e, fuseLw.transposed(0, 2, 1)) + fuseLb.expandedDimensions(axis: 1) // [32, Fc, 128]
            let kv = matmul(proj, fuseWkv.T) + fuseBkv // [32, Fc, 256]
            let kvParts = split(kv, parts: 2, axis: -1)
            let fc = e.dim(0)
            let k = kvParts[0].reshaped([Self.nBands, fc, Self.numHeads, Self.headDim]).transposed(0, 2, 3, 1) // [32, 2, 64, Fc]
            let v = kvParts[1].reshaped([Self.nBands, fc, Self.numHeads, Self.headDim]).transposed(0, 2, 1, 3) // [32, 2, Fc, 64]

            eval(enrollN, k, v)
            return EnrolledVoice(enrollN: enrollN, k: k, v: v)
        }
    }

    private lazy var compiledChunkFn: ([MLXArray]) -> [MLXArray] = {
        MLX.compile { [unowned self] inputs in
            let wav = inputs[0]
            let enrolled = EnrolledVoice(enrollN: inputs[1], k: inputs[2], v: inputs[3])
            let h = Array(inputs[4..<10])
            let c = Array(inputs[10..<16])
            let (frames, hOut, cOut) = self.forwardChunk(wav: wav, enrolled: enrolled, h: h, c: c)
            var res = [frames]
            res.append(contentsOf: hOut)
            res.append(contentsOf: cOut)
            return res
        }
    }()

    /// Pre-compiles Metal shaders / MLX graphs for the given frame counts `K` (e.g. [1, 2, 3, 4])
    /// so live streaming never incurs first-frame JIT compilation stalls.
    public func warmup(enrolled: EnrolledVoice, frameCounts: [Int] = [1, 2, 3, 4], useCompile: Bool = true) {
        Device.withDefaultDevice(device) {
            let h0 = (0..<Self.numLayers).map { _ in MLXArray.zeros([Self.nBands, Self.hiddenSize], dtype: .float32) }
            let c0 = (0..<Self.numLayers).map { _ in MLXArray.zeros([Self.nBands, Self.hiddenSize], dtype: .float32) }
            for kCount in frameCounts {
                let wavLen = kCount * Self.hopLength + Self.overlapSamples
                let wav = MLXArray.zeros([1, wavLen], dtype: .float32)
                if useCompile {
                    var args = [wav, enrolled.enrollN, enrolled.k, enrolled.v]
                    args.append(contentsOf: h0)
                    args.append(contentsOf: c0)
                    let out = compiledChunkFn(args)
                    eval(out)
                } else {
                    let (frames, hOut, cOut) = forwardChunk(wav: wav, enrolled: enrolled, h: h0, c: c0)
                    var toEval = [frames]
                    toEval.append(contentsOf: hOut)
                    toEval.append(contentsOf: cOut)
                    eval(toEval)
                }
            }
        }
    }

    func runChunkStep(
        wav: MLXArray,
        enrolled: EnrolledVoice,
        h: [MLXArray],
        c: [MLXArray],
        useCompile: Bool
    ) -> (frames: MLXArray, h: [MLXArray], c: [MLXArray]) {
        if useCompile {
            var args = [wav, enrolled.enrollN, enrolled.k, enrolled.v]
            args.append(contentsOf: h)
            args.append(contentsOf: c)
            let out = compiledChunkFn(args)
            return (out[0], Array(out[1..<7]), Array(out[7..<13]))
        }
        return forwardChunk(wav: wav, enrolled: enrolled, h: h, c: c)
    }

    /// Runs a single streaming chunk of padded audio `wav` of shape `[1, K*128 + 384]`,
    /// returning `frames [1, K, 512]` and updated LSTM states `h [6, 32, 256], c [6, 32, 256]`.
    func forwardChunk(
        wav: MLXArray,
        enrolled: EnrolledVoice,
        h: [MLXArray],
        c: [MLXArray]
    ) -> (frames: MLXArray, h: [MLXArray], c: [MLXArray]) {
        // 1. STFT
        let stftOut = conv1d(wav.expandedDimensions(axis: -1), stftW, stride: Self.hopLength) // [1, K, 514]
        let re = stftOut[0, 0..., 0..<Self.nFreqs].T // [257, K]
        let im = stftOut[0, 0..., Self.nFreqs...].T // [257, K]
        let mag = sqrt(re * re + im * im) // [257, K]
        let K = mag.dim(1)

        // 2. TFMap
        let magT = mag.T // [K, 257]
        let mixNorm = sqrt(sum(magT * magT, axis: 1, keepDims: true)) + Float(1e-12)
        let mixN = magT / mixNorm // [K, 257]
        let att = softmax(matmul(mixN, enrolled.enrollN), axis: -1) // [K, Fe]
        let tfRaw = matmul(att, enrolled.enrollN.T).T // [257, K]
        let tfNorm = sqrt(sum(tfRaw * tfRaw, axis: 0, keepDims: true)) + Float(1e-12)
        let tf = tfRaw / tfNorm
        let tfMap = sum(mag * tf, axis: 0, keepDims: true) * tf // [257, K]

        let spec = stacked([re, im, tfMap], axis: 0) // [3, 257, K]

        // 3. BandSplit + ChannelWiseLayerNorm + Linear projection
        let inEps = Float.leastNormalMagnitude
        var feats: [MLXArray] = []
        feats.reserveCapacity(groups.count)
        for (g, grp) in groups.enumerated() {
            let sub = spec[0..., grp.startFreq..<(grp.startFreq + grp.count * grp.bandwidth), 0...]
                .reshaped([3, grp.count, grp.bandwidth, K])
                .transposed(1, 0, 2, 3)
                .reshaped([grp.count, 3 * grp.bandwidth, K])
            let mu = mean(sub, axis: 1, keepDims: true)
            let diff = sub - mu
            let vr = mean(diff * diff, axis: 1, keepDims: true)
            let xn = diff / sqrt(vr + inEps) * w("in.g\(g)").expandedDimensions(axis: -1) + w("in.b\(g)").expandedDimensions(axis: -1)
            feats.append(matmul(w("in.w\(g)"), xn) + w("in.c\(g)").expandedDimensions(axis: -1))
        }
        var feat = concatenated(feats, axis: 0) // [32, 128, K]

        // 4. CrossFuse + SpeakerFuseLayer ("multiply")
        let qProj = matmul(feat.transposed(0, 2, 1), fuseWq.T) + fuseBq // [32, K, 128]
        let q = qProj.reshaped([Self.nBands, K, Self.numHeads, Self.headDim]).transposed(0, 2, 1, 3) // [32, 2, K, 64]
        let scores = softmax(matmul(q, enrolled.k), axis: -1) // [32, 2, K, Fc]
        let attn = matmul(scores, enrolled.v).transposed(0, 2, 1, 3).reshaped([Self.nBands, K, Self.featureDim])
        let gate = (matmul(attn, fuseWo.T) + fuseBo).transposed(0, 2, 1) // [32, 128, K]
        feat = feat * gate

        // 5. 6-layer BSRNN separator (causal band_rnn + bidirectional band_comm)
        var x = feat // [32, 128, K]
        var hOut: [MLXArray] = []
        var cOut: [MLXArray] = []
        hOut.reserveCapacity(Self.numLayers)
        cOut.reserveCapacity(Self.numLayers)
        let epsLN: Float = 1e-5

        for j in 0..<Self.numLayers {
            // band_rnn: cLN over channel dim 1
            let muR = mean(x, axis: 1, keepDims: true)
            let diffR = x - muR
            let varR = mean(diffR * diffR, axis: 1, keepDims: true)
            let xnR = diffR / sqrt(varR + epsLN)
                * w("sep.\(j).rnn.norm.w").reshaped([1, Self.featureDim, 1])
                + w("sep.\(j).rnn.norm.b").reshaped([1, Self.featureDim, 1])

            let (oR, hj, cj) = runLSTM(
                xnR.transposed(0, 2, 1),
                wx: w("sep.\(j).rnn.wx"),
                wh: w("sep.\(j).rnn.wh"),
                b: w("sep.\(j).rnn.b"),
                h0: h[j],
                c0: c[j]
            )
            hOut.append(hj)
            cOut.append(cj)

            let projR = matmul(oR, w("sep.\(j).rnn.proj.w").T) + w("sep.\(j).rnn.proj.b")
            let band = x + projR.transposed(0, 2, 1) // [32, 128, K]

            // band_comm: GroupNorm(1, 128) over (128, 32) per frame
            let bc = band.transposed(2, 1, 0) // [K, 128, 32]
            let muC = mean(bc, axes: [1, 2], keepDims: true)
            let diffC = bc - muC
            let varC = mean(diffC * diffC, axes: [1, 2], keepDims: true)
            let bcn = diffC / sqrt(varC + epsLN)
                * w("sep.\(j).comm.norm.w").reshaped([1, Self.featureDim, 1])
                + w("sep.\(j).comm.norm.b").reshaped([1, Self.featureDim, 1])

            let seq = bcn.transposed(0, 2, 1) // [K, 32, 128]
            let (oFwd, _, _) = runLSTM(
                seq,
                wx: w("sep.\(j).comm.fwd.wx"),
                wh: w("sep.\(j).comm.fwd.wh"),
                b: w("sep.\(j).comm.fwd.b"),
                h0: nil,
                c0: nil
            )
            let seqRev = seq[0..., .stride(by: -1), 0...]
            let (oBwdRev, _, _) = runLSTM(
                seqRev,
                wx: w("sep.\(j).comm.bwd.wx"),
                wh: w("sep.\(j).comm.bwd.wh"),
                b: w("sep.\(j).comm.bwd.b"),
                h0: nil,
                c0: nil
            )
            let oBwd = oBwdRev[0..., .stride(by: -1), 0...]
            let oBi = concatenated([oFwd, oBwd], axis: -1) // [K, 32, 512]
            let oComm = (matmul(oBi, w("sep.\(j).comm.proj.w").T) + w("sep.\(j).comm.proj.b")).transposed(0, 2, 1)
            x = (bc + oComm).transposed(2, 1, 0) // [32, 128, K]
        }

        // 6. BandMasker
        let muM = mean(x, axis: 1, keepDims: true)
        let diffM = x - muM
        let varM = mean(diffM * diffM, axis: 1, keepDims: true)
        var y = diffM / sqrt(varM + epsLN) * mkG.expandedDimensions(axis: -1) + mkB.expandedDimensions(axis: -1)
        y = tanh(matmul(mkW1, y) + mkC1.expandedDimensions(axis: -1))
        y = tanh(matmul(mkW3, y) + mkC3.expandedDimensions(axis: -1))

        var estR: [MLXArray] = []
        var estI: [MLXArray] = []
        estR.reserveCapacity(groups.count)
        estI.reserveCapacity(groups.count)

        for (g, grp) in groups.enumerated() {
            let ySub = y[grp.startBand..<(grp.startBand + grp.count), 0..., 0...]
            let o = (matmul(w("mk.w5_\(g)"), ySub) + w("mk.c5_\(g)").expandedDimensions(axis: -1))
                .reshaped([grp.count, 2, 2, grp.bandwidth, K])
            let m = o[0..., 0, 0..., 0..., 0...] * sigmoid(o[0..., 1, 0..., 0..., 0...]) // [n, 2, bw, K]
            let mr = m[0..., 0, 0..., 0...]
            let mi = m[0..., 1, 0..., 0...]
            let sr = re[grp.startFreq..<(grp.startFreq + grp.count * grp.bandwidth), 0...].reshaped([grp.count, grp.bandwidth, K])
            let si = im[grp.startFreq..<(grp.startFreq + grp.count * grp.bandwidth), 0...].reshaped([grp.count, grp.bandwidth, K])
            estR.append((sr * mr - si * mi).reshaped([grp.count * grp.bandwidth, K]))
            estI.append((sr * mi + si * mr).reshaped([grp.count * grp.bandwidth, K]))
        }

        let fullR = concatenated(estR, axis: 0) // [257, K]
        let fullI = concatenated(estI, axis: 0) // [257, K]
        let frames = (matmul(fullR.T, istftBr) + matmul(fullI.T, istftBi)).expandedDimensions(axis: 0) // [1, K, 512]
        return (frames, hOut, cOut)
    }

    private func runLSTM(
        _ x: MLXArray,
        wx: MLXArray,
        wh: MLXArray,
        b: MLXArray,
        h0: MLXArray?,
        c0: MLXArray?
    ) -> (out: MLXArray, lastH: MLXArray, lastC: MLXArray) {
        let proj = addMM(b, x, wx.T) // [B, T, 4H]
        let steps = proj.dim(1)
        let batch = proj.dim(0)
        var h = h0 ?? MLXArray.zeros([batch, Self.hiddenSize], dtype: .float32)
        var c = c0 ?? MLXArray.zeros([batch, Self.hiddenSize], dtype: .float32)
        var allH: [MLXArray] = []
        allH.reserveCapacity(steps)

        for t in 0..<steps {
            let ifgo = addMM(proj[0..., t, 0...], h, wh.T)
            let p = split(ifgo, parts: 4, axis: -1)
            let i = sigmoid(p[0])
            let f = sigmoid(p[1])
            let g = tanh(p[2])
            let o = sigmoid(p[3])
            c = f * c + i * g
            h = o * tanh(c)
            allH.append(h)
        }
        return (stacked(allH, axis: 1), h, c)
    }
}

public struct EnrolledVoice {
    public let enrollN: MLXArray
    public let k: MLXArray
    public let v: MLXArray
}

/// Stateful streaming wrapper for VoxLockMLXModel.
/// Reflect-pads the start by 256 samples, runs chunks of K frames (K*128 + 384),
/// overlap-adds at 128-sample hop with Hann^2 normalization, and applies -0.5 output gain.
public final class VoxLockMLXStream {
    public let model: VoxLockMLXModel
    public let enrolled: EnrolledVoice
    public let useCompile: Bool

    private var h: [MLXArray]
    private var c: [MLXArray]
    private var started = false
    private var inputBuf: [Float] = []
    private var olaBuf = [Float](repeating: 0, count: VoxLockMLXModel.nFFT)
    private var winBuf = [Float](repeating: 0, count: VoxLockMLXModel.nFFT)
    private var skipFirst = VoxLockMLXModel.padSamples

    public init(model: VoxLockMLXModel, enrolled: EnrolledVoice, useCompile: Bool = true) {
        self.model = model
        self.enrolled = enrolled
        self.useCompile = useCompile
        self.h = (0..<VoxLockMLXModel.numLayers).map { _ in
            MLXArray.zeros([VoxLockMLXModel.nBands, VoxLockMLXModel.hiddenSize], dtype: .float32)
        }
        self.c = (0..<VoxLockMLXModel.numLayers).map { _ in
            MLXArray.zeros([VoxLockMLXModel.nBands, VoxLockMLXModel.hiddenSize], dtype: .float32)
        }
        Device.withDefaultDevice(model.device) {
            eval(self.h + self.c)
        }
    }

    public func push(_ samples16k: [Float]) -> [Float] {
        guard !samples16k.isEmpty else { return [] }
        if !started {
            started = true
            // Reflect-pad first 256 samples (matching torch.stft center=True)
            let padLen = VoxLockMLXModel.padSamples
            if samples16k.count > padLen {
                for i in stride(from: padLen, through: 1, by: -1) {
                    inputBuf.append(samples16k[i])
                }
            } else {
                for i in 0..<padLen {
                    let idx = min(samples16k.count - 1, padLen - i)
                    inputBuf.append(samples16k[max(0, idx)])
                }
            }
        }
        inputBuf.append(contentsOf: samples16k)

        let nFrames = (inputBuf.count >= VoxLockMLXModel.nFFT)
            ? (1 + (inputBuf.count - VoxLockMLXModel.nFFT) / VoxLockMLXModel.hopLength)
            : 0
        guard nFrames > 0 else { return [] }

        let segLen = (nFrames - 1) * VoxLockMLXModel.hopLength + VoxLockMLXModel.nFFT
        let seg = Array(inputBuf[0..<segLen])
        // Keep 384-sample overlap tail
        inputBuf.removeFirst(nFrames * VoxLockMLXModel.hopLength)

        let frameData: [Float] = Device.withDefaultDevice(model.device) {
            let wavArr = MLXArray(seg, [1, seg.count])
            let (frames, hNew, cNew) = model.runChunkStep(wav: wavArr, enrolled: enrolled, h: h, c: c, useCompile: useCompile)
            var toEval: [MLXArray] = [frames]
            toEval.append(contentsOf: hNew)
            toEval.append(contentsOf: cNew)
            eval(toEval)
            self.h = hNew
            self.c = cNew
            return frames.asArray(Float.self)
        }

        return overlapAdd(framesFlat: frameData, count: nFrames)
    }

    public func flush() -> [Float] {
        // Reflect-pad tail by 256 samples + any needed remainder
        var out: [Float] = []
        let nTail = inputBuf.count
        var tail = [Float](repeating: 0, count: VoxLockMLXModel.padSamples)
        for i in 0..<VoxLockMLXModel.padSamples {
            let idx = max(0, nTail - 2 - i)
            tail[i] = nTail > 0 ? inputBuf[idx] : 0
        }
        out.append(contentsOf: push(tail))
        // Drain remaining 384 overlap-add samples (skip last 256 reflect pad)
        let remReady = max(0, olaBuf.count - VoxLockMLXModel.padSamples)
        for i in 0..<remReady {
            let w = winBuf[i] > 1e-11 ? winBuf[i] : 1.0
            let sample = (olaBuf[i] / w) * VoxLockMLXModel.outputGain
            if skipFirst > 0 {
                skipFirst -= 1
            } else {
                out.append(sample)
            }
        }
        return out
    }

    private func overlapAdd(framesFlat: [Float], count: Int) -> [Float] {
        var ready: [Float] = []
        ready.reserveCapacity(count * VoxLockMLXModel.hopLength)
        let nFFT = VoxLockMLXModel.nFFT
        let hop = VoxLockMLXModel.hopLength
        let hannSq = model.hannSq

        for k in 0..<count {
            let base = k * nFFT
            for i in 0..<nFFT {
                olaBuf[i] += framesFlat[base + i]
                winBuf[i] += hannSq[i]
            }
            for i in 0..<hop {
                let w = winBuf[i] > 1e-11 ? winBuf[i] : 1.0
                let sample = (olaBuf[i] / w) * VoxLockMLXModel.outputGain
                if skipFirst > 0 {
                    skipFirst -= 1
                } else {
                    ready.append(sample)
                }
            }
            olaBuf.removeFirst(hop)
            olaBuf.append(contentsOf: repeatElement(0, count: hop))
            winBuf.removeFirst(hop)
            winBuf.append(contentsOf: repeatElement(0, count: hop))
        }
        return ready
    }
}
