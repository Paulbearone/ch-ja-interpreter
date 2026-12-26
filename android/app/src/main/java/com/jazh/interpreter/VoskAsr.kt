package com.jazh.interpreter

import org.json.JSONObject
import org.vosk.Model
import org.vosk.Recognizer

/**
 * Vosk 离线识别封装。
 *
 * Vosk 是流式的：喂一块音频，当它判断一句话结束时会返回结果。
 * 由于我们已经在外面做了断句，这里对每段独立建一个识别器，避免跨句串味。
 */
class VoskAsr(
    private val modelPath: String,
    private val sampleRate: Float = 16000f,
) {
    private lateinit var model: Model
    private val lock = Any()

    var ready = false
        private set

    fun load(): Boolean {
        synchronized(lock) {
            return try {
                model = Model(modelPath)
                ready = true
                true
            } catch (e: Exception) {
                ready = false
                false
            }
        }
    }

    /**
     * 识别一整段语音。返回识别文本，失败或空返回 null。
     * 注意 Vosk 对单段过长音频较慢，调用方应保证传入的是断好的句子。
     */
    fun transcribe(audio: FloatArray): String? {
        if (!ready || audio.size < sampleRate.toInt() / 4) return null
        synchronized(lock) {
            var rec: Recognizer? = null
            return try {
                rec = Recognizer(model, sampleRate)
                val shorts = ShortArray(audio.size)
                for (i in audio.indices) {
                    val v = (audio[i] * 32767f).toInt()
                    shorts[i] = v.coerceIn(-32768, 32767).toShort()
                }
                val ok = rec.acceptWaveForm(shorts, shorts.size)
                val json = if (ok) rec.result else rec.finalResult
                val text = JSONObject(json).optString("text", "").trim()
                if (text.isEmpty()) null else text
            } catch (e: Exception) {
                null
            } finally {
                try {
                    rec?.close()
                } catch (_: Exception) {
                }
            }
        }
    }

    fun close() {
        synchronized(lock) {
            try {
                if (ready) model.close()
            } catch (_: Exception) {
            }
            ready = false
        }
    }
}
