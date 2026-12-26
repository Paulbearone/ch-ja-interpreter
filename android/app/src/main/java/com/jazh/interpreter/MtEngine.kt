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
    private lateinit var env: OrtEnvironment
    private lateinit var encoder: OrtSession
    private lateinit var decoder: OrtSession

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
                ready = false
                return false
            }
            env = OrtEnvironment.getEnvironment()
            val opt = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(4)
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            }
            encoder = env.createSession(encFile.absolutePath, opt)
            decoder = env.createSession(decFile.absolutePath, opt)

            pickName(encoder, "input_ids")?.let { encIdsName = it }
            pickName(encoder, "attention_mask")?.let { encMaskName = it }
            pickName(decoder, "input_ids")?.let { decIdsName = it }
            pickName(decoder, "encoder_hidden_states")?.let { decHidName = it }
            pickName(decoder, "encoder_attention_mask")?.let { decMaskName = it }
            ready = true
            true
        } catch (e: Exception) {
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

    private fun translateIds(src: IntArray): String? {
        val srcLen = src.size.toLong()
        val srcLong = LongArray(src.size) { src[it].toLong() }
        val maskLong = LongArray(src.size) { 1L }

        val encIds = OnnxTensor.createTensor(
            env, LongBuffer.wrap(srcLong), longArrayOf(1, srcLen)
        )
        val encMask = OnnxTensor.createTensor(
            env, LongBuffer.wrap(maskLong), longArrayOf(1, srcLen)
        )

        var hidden: OnnxTensor? = null
        try {
            encoder.run(mapOf(encIdsName to encIds, encMaskName to encMask)).use { r ->
                hidden = r[0] as OnnxTensor
                val shape = hidden!!.info.shape          // [1, src_len, d_model]
                val buf = hidden!!.floatBuffer
                val flat = FloatArray(buf.remaining())
                buf.get(flat)
                return decodeLoop(flat, shape, maskLong)
            }
        } finally {
            encIds.close()
            encMask.close()
            try {
                hidden?.close()
            } catch (_: Exception) {
            }
        }
    }

    private fun decodeLoop(
        hiddenFlat: FloatArray,
        hiddenShape: LongArray,
        maskLong: LongArray,
    ): String? {
        val maskT = OnnxTensor.createTensor(
            env, LongBuffer.wrap(maskLong), longArrayOf(1, maskLong.size.toLong())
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
                val hidT = OnnxTensor.createTensor(
                    env, FloatBuffer.wrap(hiddenFlat), hiddenShape
                )
                var logitsT: OnnxTensor? = null
                val next: Int
                try {
                    decoder.run(
                        mapOf(
                            decIdsName to idsT,
                            decHidName to hidT,
                            decMaskName to maskT,
                        )
                    ).use { r ->
                        logitsT = r[0] as OnnxTensor
                        val shape = logitsT!!.info.shape      // [1, seq, vocab]
                        val vocab = shape[2].toInt()
                        val buf = logitsT!!.floatBuffer
                        val total = buf.remaining()
                        val start = total - vocab
                        buf.position(start)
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
                    hidT.close()
                    try {
                        logitsT?.close()
                    } catch (_: Exception) {
                    }
                }

                if (next == tok.eosId || next == tok.padId) break
                generated.add(next)
            }
            val outIds = generated.drop(1).toIntArray()
            outText = tok.decode(outIds)
        } finally {
            maskT.close()
        }
        return if (outText.isNullOrBlank()) null else outText
    }

    fun close() {
        try {
            if (ready) {
                encoder.close()
                decoder.close()
            }
        } catch (_: Exception) {
        }
        ready = false
    }
}
