package com.jazh.interpreter

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.nio.FloatBuffer
import java.nio.LongBuffer

/**
 * opus-mt（Marian）中日翻译的 ONNX Runtime 推理。
 *
 * 这里故意不用 KV cache：每一步都重新跑整个已生成序列。
 * 好处是不用管 past_key_values 那一堆张量的搬运，代码短、出错面小；
 * 代价是长句慢一些——6 层 512 维的模型，60 步大约多花几百毫秒，可以接受。
 */
class MtEngine(
    private val dir: File,
    private val tok: SpTokenizer,
    private val maxNewTokens: Int = 96,
) {
    private var env: OrtEnvironment = OrtEnvironment.getEnvironment()

    // 用可空字段而不是 lateinit：load() 可能只成功一半（encoder 成了、decoder 失败），
    // 那时仍然必须能把已经建好的那个关掉，不能靠 ready 标志判断。
    private var encoder: OrtSession? = null
    private var decoder: OrtSession? = null

    // 输入名从模型里读，避免写死（optimum 不同版本命名略有差异）
    private var encIdsName = "input_ids"
    private var encMaskName = "attention_mask"
    private var decIdsName = "input_ids"
    private var decHidName = "encoder_hidden_states"
    private var decMaskName = "encoder_attention_mask"

    var ready = false
        private set

    fun load(): Boolean {
        return try {
            val encFile = File(dir, "encoder_model.onnx")
            val decFile = File(dir, "decoder_model.onnx")
            if (!encFile.exists() || !decFile.exists()) {
                false
            } else {
                env = OrtEnvironment.getEnvironment()
                // SessionOptions 建完 session 就没用了，必须自己关，否则每次 load 漏一点原生内存
                OrtSession.SessionOptions().use { opt ->
                    opt.setIntraOpNumThreads(4)
                    opt.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                    // 建一个就立刻挂到字段上：第二个失败时 catch 才关得到第一个
                    encoder = env.createSession(encFile.absolutePath, opt)
                    decoder = env.createSession(decFile.absolutePath, opt)
                }
                val enc = encoder!!
                val dec = decoder!!

                pickName(enc, "input_ids")?.let { encIdsName = it }
                pickName(enc, "attention_mask")?.let { encMaskName = it }
                pickName(dec, "input_ids")?.let { decIdsName = it }
                pickName(dec, "encoder_hidden_states")?.let { decHidName = it }
                pickName(dec, "encoder_attention_mask")?.let { decMaskName = it }
                ready = true
                true
            }
        } catch (e: Exception) {
            // 半途失败：把已经建好的 session 关掉。原来这里只置 ready=false，
            // 而 close() 被 if(ready) 挡住，encoder 就永久泄漏（重试一次再漏一份权重）
            runCatching { encoder?.close() }
            runCatching { decoder?.close() }
            encoder = null
            decoder = null
            ready = false
            false
        }
    }

    private fun pickName(session: OrtSession, want: String): String? {
        for (n in session.inputNames) {
            if (n == want) return n
        }
        for (n in session.inputNames) {
            if (n.contains(want) || want.contains(n)) return n
        }
        return null
    }

    /** 翻译一句。失败返回 null。 */
    fun translate(text: String): String? {
        if (!ready) return null
        val src = tok.encode(text, appendEos = true)
        if (src.isEmpty()) return null
        return try {
            translateIds(src)
        } catch (e: Exception) {
            null
        }
    }

    /** 最近一次 translate 里被丢弃的 unk 数，用来在字幕上提示「这句缺字」。 */
    val lastUnkCount: Int get() = tok.lastUnkCount

    private fun translateIds(src: IntArray): String? {
        val enc = encoder ?: return null
        val srcLen = src.size.toLong()
        val srcLong = LongArray(src.size) { src[it].toLong() }
        val maskLong = LongArray(src.size) { 1L }

        val encIds = OnnxTensor.createTensor(
            env, LongBuffer.wrap(srcLong), longArrayOf(1, srcLen)
        )
        val encMask = OnnxTensor.createTensor(
            env, LongBuffer.wrap(maskLong), longArrayOf(1, srcLen)
        )

        try {
            // Result 关闭时会释放它自己持有的 tensor（含 r[0]），
            // 所以这里绝对不能再对 hidden 手动 close —— 那是二次释放
            enc.run(mapOf(encIdsName to encIds, encMaskName to encMask)).use { r ->
                val hidden = r[0] as OnnxTensor
                val shape = hidden.info.shape          // [1, src_len, d_model]
                val buf = hidden.floatBuffer
                val flat = FloatArray(buf.remaining())
                buf.get(flat)
                return decodeLoop(flat, shape, maskLong)
            }
        } finally {
            encIds.close()
            encMask.close()
        }
    }

    private fun decodeLoop(
        hiddenFlat: FloatArray,
        hiddenShape: LongArray,
        maskLong: LongArray,
    ): String? {
        val dec = decoder ?: return null
        val maskT = OnnxTensor.createTensor(
            env, LongBuffer.wrap(maskLong), longArrayOf(1, maskLong.size.toLong())
        )
        // 编码器输出在整个解码过程中是不变的：原来每步都重建一次，
        // 60 步就是 60 次整份拷贝 + JNI 调用。这里只建一次。
        val hidT = OnnxTensor.createTensor(
            env, FloatBuffer.wrap(hiddenFlat), hiddenShape
        )
        val generated = ArrayList<Int>(maxNewTokens)
        generated.add(tok.decoderStartId)
        var outText: String? = null

        try {
            while (generated.size <= maxNewTokens) {
                val seqLen = generated.size
                val idsLong = LongArray(seqLen) { generated[it].toLong() }
                val idsT = OnnxTensor.createTensor(
                    env, LongBuffer.wrap(idsLong), longArrayOf(1, seqLen.toLong())
                )
                var next = -1
                try {
                    // 同理：logits 由 Result 负责释放
                    dec.run(
                        mapOf(
                            decIdsName to idsT,
                            decHidName to hidT,
                            decMaskName to maskT,
                        )
                    ).use { r ->
                        val logits = r[0] as OnnxTensor
                        val vocab = logits.info.shape[2].toInt()   // [1, seq, vocab]
                        val buf = logits.floatBuffer
                        buf.position(buf.remaining() - vocab)      // 只取最后一步
                        var bestId = 0
                        var bestVal = Float.NEGATIVE_INFINITY
                        for (i in 0 until vocab) {
                            val v = buf.get()
                            if (v > bestVal) {
                                bestVal = v
                                bestId = i
                            }
                        }
                        next = bestId
                    }
                } finally {
                    idsT.close()
                }

                if (next < 0) break
                if (next == tok.eosId || next == tok.padId) break
                generated.add(next)
            }
            val outIds = generated.drop(1).toIntArray()
            outText = tok.decode(outIds)
        } finally {
            maskT.close()
            hidT.close()
        }
        return if (outText.isNullOrBlank()) null else outText
    }

    fun close() {
        runCatching { encoder?.close() }
        runCatching { decoder?.close() }
        encoder = null
        decoder = null
        ready = false
    }
}
