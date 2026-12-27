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

    /**
     * 去掉尾部残留静音。
     *
     * 旧实现从尾部一路往前砍，只要窗口 RMS 低于阈值就继续，最远能砍 2 秒——
     * 而中文句尾常有轻声、气声、拖长音，RMS 本来就在阈值以下，
     * 于是「后半句被吃掉」。现在改成：
     *   1. 只在最后 1.5 秒范围内判定，绝不越界；
     *   2. 判定阈值放宽 20%，弱语音算作有声；
     *   3. 找到有声窗后仍保留 150ms 尾音余量，防止削掉字尾收气。
     */
    private fun trimTail(audio: FloatArray): FloatArray {
        val win = 160
        val maxScan = (sampleRate * 1.5f).toInt()
        val lower = (audio.size - maxScan).coerceAtLeast(0)
        var end = audio.size
        while (end - win >= lower) {
            var s = 0.0
            for (i in end - win until end) s += audio[i].toDouble() * audio[i]
            val rms = sqrt(s / win).toFloat()
            if (rms > threshold * 0.8f) break
            end -= win
        }
        val tail = (sampleRate * 150 / 1000)
        end = (end + tail).coerceAtMost(audio.size)
        if (end >= audio.size) return audio
        val trimmed = FloatArray(end)
        System.arraycopy(audio, 0, trimmed, 0, end)
        return trimmed
    }
}
