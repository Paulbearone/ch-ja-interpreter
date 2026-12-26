package com.jazh.interpreter

import kotlin.math.sqrt

/**
 * 能量门限断句。和电脑版同一套逻辑：
 * 静音超过设定时长就切一句，最长不超过 12 秒硬切。
 * 带 preroll，避免吞掉开头的字。
 */
class VadSegmenter(
    private val sampleRate: Int = 16000,
    var silenceMs: Int = 800,
    var minSpeechMs: Int = 320,
    var maxSegSeconds: Double = 12.0,
    // 0.008 ≈ -42 dBFS，比电脑版略低一点，照顾手机麦克风增益普遍偏小
    var threshold: Float = 0.008f,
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

    fun setSilence(ms: Int) {
        silenceMs = ms
        silenceFrames = sampleRate * ms / 1000
    }

    /** 推入一块音频（16k 单声道 float），返回本次切出的完整语句。 */
    fun push(chunk: FloatArray): FloatArray? {
        if (chunk.isEmpty()) return null
        var sum = 0.0
        for (v in chunk) sum += v.toDouble() * v
        val rms = sqrt(sum / chunk.size).toFloat()
        val voiced = rms > threshold

        if (!speaking) {
            pre.add(chunk)
            val keep = (preroll / chunk.size).coerceAtLeast(1) + 2
            while (pre.size > keep) pre.removeAt(0)
            if (voiced) {
                speaking = true
                buf.clear()
                buf.addAll(pre)
                bufLen = 0
                for (c in buf) bufLen += c.size
                silenceLen = 0
                pre.clear()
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
    fun flush(): FloatArray? {
        if (!speaking) {
            reset()
            return null
        }
        val out = concat(buf, bufLen)
        reset()
        return if (out != null && out.size >= minSpeech) out else null
    }

    fun reset() {
        buf.clear()
        bufLen = 0
        speaking = false
        silenceLen = 0
        pre.clear()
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

    /** 去掉尾巴上多留的静音，减少识别器的负担。 */
    private fun trimTail(audio: FloatArray): FloatArray {
        val keep = sampleRate * 200 / 1000
        var end = audio.size
        val floor = (audio.size - sampleRate * 2).coerceAtLeast(0)
        while (end > floor + keep) {
            var s = 0.0
            val from = (end - 160).coerceAtLeast(0)
            for (i in from until end) s += audio[i].toDouble() * audio[i]
            val rms = sqrt(s / (end - from).coerceAtLeast(1)).toFloat()
            if (rms > threshold) break
            end -= 160
        }
        if (end >= audio.size) return audio
        val trimmed = FloatArray(end)
        System.arraycopy(audio, 0, trimmed, 0, end)
        return trimmed
    }
}
