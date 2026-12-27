package com.jazh.interpreter

import org.json.JSONObject
import org.vosk.Model
import org.vosk.Recognizer

/**
 * Vosk 离线识别封装。
 *
 * Vosk 是流式解码器：内部按 10ms 帧推进，遇到静音会自行判句。
 * 旧实现有两个毛病：
 *   1. 每段都新建 Recognizer，等于每句话都冷启动，且构造开销白白付出；
 *   2. 把整段（最长 12 秒）一次 acceptWaveForm 塞进去，只在最后取一次结果，
 *      等于放弃了流式解码的中间判决。
 *
 * 现在改为：识别器常驻复用（每段结束调 finalResult，Vosk 内部状态自动重置），
 * 音频按 250ms 分块喂，块间及时取 result，贴近官方推荐用法。
 */
class VoskAsr(
    private val modelPath: String,
    private val sampleRate: Float = 16000f,
) {
    private companion object {
        /** 每块 250ms @16k。太小增加调用开销，太大接近旧行为，250ms 是折中。 */
        const val BLOCK_MS = 250
    }

    private var model: Model? = null
    private var rec: Recognizer? = null
    private val lock = Any()

    /** 短于这个长度的音频直接丢弃，避免用噪声段拖慢识别。 */
    private val minSamples = (sampleRate * 0.4f).toInt()

    var ready = false
        private set

    fun load(): Boolean {
        synchronized(lock) {
            return try {
                val m = Model(modelPath)
                model = m
                rec = Recognizer(m, sampleRate)
                ready = true
                true
            } catch (e: Exception) {
                runCatching { rec?.close() }
                runCatching { model?.close() }
                rec = null
                model = null
                ready = false
                false
            }
        }
    }

    /**
     * 识别一整段语音。返回识别文本，失败或空返回 null。
     * 调用方应保证传入的是断好的句子。
     */
    fun transcribe(audio: FloatArray): String? {
        if (!ready || audio.size < minSamples) return null
        synchronized(lock) {
            val r = rec ?: return null
            return try {
                val shorts = ShortArray(audio.size)
                for (i in audio.indices) {
                    shorts[i] = (audio[i] * 32767f).toInt().coerceIn(-32768, 32767).toShort()
                }

                val block = (sampleRate * BLOCK_MS / 1000f).toInt().coerceAtLeast(160)
                val sb = StringBuilder()
                var off = 0
                while (off < shorts.size) {
                    val n = minOf(block, shorts.size - off)
                    val slice = if (off == 0 && n == shorts.size) shorts
                    else shorts.copyOfRange(off, off + n)
                    if (r.acceptWaveForm(slice, n)) {
                        appendText(sb, JSONObject(r.result).optString("text", ""))
                    }
                    off += n
                }
                // finalResult 输出剩余内容，同时把识别器内部状态清空，下一段可以接着用。
                appendText(sb, JSONObject(r.finalResult).optString("text", ""))

                val text = sb.toString().trim()
                if (text.isEmpty()) null else text
            } catch (e: Exception) {
                // 识别器状态可能已经损坏，重建一个，保证下一段还能用。
                runCatching { r.close() }
                rec = model?.let { m -> runCatching { Recognizer(m, sampleRate) }.getOrNull() }
                null
            }
        }
    }

    private fun appendText(sb: StringBuilder, t: String) {
        val s = t.trim()
        if (s.isEmpty()) return
        if (sb.isNotEmpty()) sb.append(' ')
        sb.append(s)
    }

    fun close() {
        synchronized(lock) {
            runCatching { rec?.close() }
            runCatching { model?.close() }
            rec = null
            model = null
            ready = false
        }
    }
}
