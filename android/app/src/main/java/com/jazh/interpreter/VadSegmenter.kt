package com.jazh.interpreter

import kotlin.math.sqrt

/**
 * 能量门限断句。和电脑版同一套逻辑：
 * 静音超过设定时长就切一句，最长不超过 12 秒硬切。
 * 带 preroll，避免吞掉开头的字。
 */
class VadSegmenter(
    private val sampleRate: Int = 16000,
    // 1400ms：中文口语一句话内部的自然停顿常有 0.8-1.2 秒，原来 800ms 会把整句切成碎片，
    // 碎片单独识别只剩几个字，拼起来自然不成句。这个值是「整句识别准不准」的第一影响因素。
    var silenceMs: Int = 1400,
    // 400ms：太短的段多半是咳嗽、键盘、椅子声，送进识别只会污染结果
    var minSpeechMs: Int = 400,
    // 18 秒：原来 12 秒会把一段完整表述从中间硬切，中文 4-5 字/秒，12 秒只够 50 来字
    var maxSegSeconds: Double = 18.0,
    // 0.008 ≈ -42 dBFS，比电脑版略低一点，照顾手机麦克风增益普遍偏小
    var threshold: Float = 0.008f,
    // 自适应阈值：用最近 3 秒的能量分位数估底噪，阈值跟着底噪走。
    // 固定阈值在两种场景会直接失效：嘈杂环境底噪高于阈值 → 永远判为「有人说话」，
    // 等不到静音只能靠 18 秒硬切；远场轻声低于阈值 → 一个字都送不进识别。
    var adaptive: Boolean = true,
) {
    private var silenceFrames = sampleRate * silenceMs / 1000
    private val minSpeech = sampleRate * minSpeechMs / 1000
    private val maxSeg = (sampleRate * maxSegSeconds).toInt()
    private val preroll = sampleRate * 250 / 1000

    private val buf = ArrayList<FloatArray>(64)
    private var bufLen = 0
    private var speaking = false
    private var silenceLen = 0
    private val pre = ArrayList<FloatArray>(8)
    private var preLen = 0

    // ---- 漏检兜底 ----
    /** 连续「有能量却没到阈值」的累计采样点，超过 2.5 秒就强制起一句（见 push 里的说明）。 */
    private var idleLen = 0
    private var idleMaxRms = 0f

    // ---- 底噪跟踪 ----
    /** 最近 3 秒（300 帧 × 10ms）的块能量，用来估底噪。 */
    private val rmsHist = FloatArray(300)
    private var histPos = 0
    private var histCount = 0
    private var histTick = 0
    private var noiseFloor = 0.003f

    /** 当前生效的判定阈值。自适应模式下随环境底噪浮动。 */
    private fun currentThreshold(): Float {
        if (!adaptive) return threshold
        // 下限 0.003（约 -50 dBFS）：安静房间远场说话 RMS 常在 0.005 上下，
        // 下限压到 0.004 会把这类声音整个挡在门外（实测失败过）。
        // 上限原来给 0.03，本项目仿真证明过它的害处：地铁/商场底噪 noiseFloor 到 0.01，
        // ×3 就被夹到 0.03，而手机远场正常说话 RMS 才 0.02~0.04，
        // 于是大量语音帧被判成静音 → 等不到静音 → 只能靠 maxSeg 硬切，
        // 切出 11 秒以上的长段，Vosk small 在长段上解码漂移，输出与内容无关的文本。
        // 上限收到 0.015（约 -36 dBFS），既容得下嘈杂环境，又不会把语音挡在门外。
        return (noiseFloor * 3.0f).coerceIn(0.003f, 0.015f)
    }

    /**
     * 重算底噪：取最近窗口的 10% 分位。
     * 用分位数而不是均值，是因为均值会被说话声带高；10% 分位基本只在静音帧上取到值。
     */
    private fun recomputeFloor() {
        val n = histCount
        if (n < 10) return
        val tmp = FloatArray(n)
        System.arraycopy(rmsHist, 0, tmp, 0, n)
        tmp.sort()
        noiseFloor = tmp[(n * 0.1f).toInt().coerceIn(0, n - 1)]
    }

    fun setSilence(ms: Int) {
        silenceMs = ms
        silenceFrames = sampleRate * ms / 1000
    }

    /**
     * 推入一块音频（16k 单声道 float），返回本次切出的完整语句。
     * 加同步：采集线程在 push，播报结束可能在 TTS 线程调 reset，两边不能交叉改状态。
     */
    @Synchronized
    fun push(chunk: FloatArray): FloatArray? {
        if (chunk.isEmpty()) return null
        var sum = 0.0
        for (v in chunk) sum += v.toDouble() * v
        val rms = sqrt(sum / chunk.size).toFloat()

        // 底噪跟踪：每帧记一次能量。起步阶段每 10 帧重算一次，尽快收敛（约 0.2 秒拿到可信底噪）；
        // 稳定后降到每 50 帧（0.5 秒）一次，避免频繁排序。
        rmsHist[histPos] = rms
        histPos = (histPos + 1) % rmsHist.size
        if (histCount < rmsHist.size) histCount++
        histTick++
        val period = if (histCount < 30) 10 else 50
        if (histTick >= period) {
            histTick = 0
            recomputeFloor()
        }

        val voiced = rms > currentThreshold()

        if (!speaking) {
            pre.add(chunk)
            preLen += chunk.size
            // 保留 2.6 秒：正常触发时只用尾部 250ms 当 preroll，
            // 漏检兜底触发时整段带上（那 2.6 秒本来就在说话）。
            val keepLong = (sampleRate * 2.6f / chunk.size).toInt().coerceAtLeast(1) + 2
            while (pre.size > keepLong) {
                preLen -= pre.removeAt(0).size
            }

            // 漏检兜底：连续 2.5 秒有能量（高于绝对下限 gate2）却没到自适应阈值，就直接起一句。
            // 这是「有声音、一个字也没有」的通用解：整段录音都是语音时，底噪被高估成
            // 说话声本身，阈值顶到 0.015，语音全被当静音（FLEURS 的 en_00/en_02/ja_20 就是这样）。
            val gate2 = maxOf(0.0035f, noiseFloor * 1.2f)
            if (rms > gate2) {
                idleLen += chunk.size
                if (rms > idleMaxRms) idleMaxRms = rms
            } else {
                idleLen = 0
                idleMaxRms = 0f
            }
            val forced = idleLen >= (sampleRate * 2.5f).toInt() && idleMaxRms > gate2

            if (voiced || forced) {
                speaking = true
                buf.clear()
                if (forced) {
                    buf.addAll(pre)
                } else {
                    val keep = (preroll / chunk.size).coerceAtLeast(1) + 2
                    val from = (pre.size - keep).coerceAtLeast(0)
                    for (i in from until pre.size) buf.add(pre[i])
                }
                bufLen = 0
                for (c in buf) bufLen += c.size
                silenceLen = 0
                pre.clear()
                preLen = 0
                idleLen = 0
                idleMaxRms = 0f
            }
            return null
        }

        buf.add(chunk)
        bufLen += chunk.size
        silenceLen = if (voiced) 0 else silenceLen + chunk.size

        if (silenceLen >= silenceFrames || bufLen >= maxSeg) {
            val out = concat(buf, bufLen)
            reset()
            return if (out != null && out.size >= minSpeech) trimTail(out) else null
        }
        return null
    }

    /** 点停止时把剩余缓冲吐出来。 */
    @Synchronized
    fun flush(): FloatArray? {
        if (!speaking) {
            reset()
            return null
        }
        val out = concat(buf, bufLen)
        reset()
        return if (out != null && out.size >= minSpeech) out else null
    }

    /**
     * 清空断句状态。
     * 播报结束必须调一次：播报期间采集被 mute，断句器收不到输入，
     * 如果 mute 前正在说话，恢复后新的话会和残段拼在一起，切出半截字幕。
     * 底噪估计不清，环境噪声是持续的，清了反而要重新学 3 秒。
     */
    @Synchronized
    fun reset() {
        buf.clear()
        bufLen = 0
        speaking = false
        silenceLen = 0
        pre.clear()
        preLen = 0
        idleLen = 0
        idleMaxRms = 0f
    }

    private fun concat(list: List<FloatArray>, total: Int): FloatArray? {
        if (total <= 0) return null
        val out = FloatArray(total)
        var p = 0
        for (c in list) {
            System.arraycopy(c, 0, out, p, c.size)
            p += c.size
        }
        return out
    }

    /**
     * 去掉尾部残留静音。
     *
     * 旧实现从尾部一路往前砍，只要窗口 RMS 低于阈值就继续，最远能砍 2 秒——
     * 而中文句尾常有轻声、气声、拖长音，RMS 本来就在阈值以下，
     * 于是「后半句被吃掉」。现在改成：
     *   1. 只在最后 1.5 秒范围内判定，绝不越界；
     *   2. 判定阈值用 currentThreshold()（随底噪浮动）再放宽 20%，弱语音算作有声；
     *      原来这里错用了构造参数 threshold（固定 0.008），嘈杂环境底噪高于 0.0064 时
     *      会把整段一路砍到 lower 边界，实测能把整句削空，是「有声音没字幕」的来源之一；
     *   3. 找到有声窗后仍保留 150ms 尾音余量，防止削掉字尾收气；
     *   4. 削完若短于 minSpeech，判定为「误削」，整段原样返回。
     */
    private fun trimTail(audio: FloatArray): FloatArray {
        val win = 160
        val maxScan = (sampleRate * 1.5f).toInt()
        val lower = (audio.size - maxScan).coerceAtLeast(0)
        val gate = currentThreshold() * 0.8f
        var end = audio.size
        while (end - win >= lower) {
            var s = 0.0
            for (i in end - win until end) s += audio[i].toDouble() * audio[i]
            val rms = sqrt(s / win).toFloat()
            if (rms > gate) break
            end -= win
        }
        val tail = (sampleRate * 150 / 1000)
        end = (end + tail).coerceAtMost(audio.size)
        if (end >= audio.size) return audio
        // 防误削：削得太狠说明根本不是在削静音，宁可带着尾巴送识别。
        if (end < minSpeech) return audio
        val trimmed = FloatArray(end)
        System.arraycopy(audio, 0, trimmed, 0, end)
        return trimmed
    }
}
