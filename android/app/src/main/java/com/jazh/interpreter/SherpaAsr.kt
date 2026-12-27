package com.jazh.interpreter

import android.content.res.AssetManager
import com.k2fsa.sherpa.onnx.FeatureConfig
import com.k2fsa.sherpa.onnx.OfflineModelConfig
import com.k2fsa.sherpa.onnx.OfflineParaformerModelConfig
import com.k2fsa.sherpa.onnx.OfflineRecognizer
import com.k2fsa.sherpa.onnx.OfflineRecognizerConfig
import com.k2fsa.sherpa.onnx.OfflineSenseVoiceModelConfig
import com.k2fsa.sherpa.onnx.OfflineTransducerModelConfig

/**
 * 离线语音识别（sherpa-onnx）。
 *
 * 为什么换掉 Vosk small：用 30 条 FLEURS 真人录音（16k 单声道，非合成音）实测，
 *   Vosk small    中文 CER 20.9% / 日文 CER 25.0%
 *   Paraformer    中文 CER 10.6%（small 版，78MB）
 *   Zipformer     日文 CER 10.1%
 * 也就是同样一句话，错误字数几乎减半。Vosk 在真人近场语音上掉得厉害，
 * 这正是用户反馈「整句很糟糕」「日文像在说毫不相干的事」的量化来源。
 *
 * 模型直接从 assets 读（newFromAsset），不复制到 filesDir：
 * 247MB 拷一次要几十秒，且会占双倍存储。
 * 前提是 build.gradle 里 noCompress 覆盖了 onnx/mvn/yaml/txt——压缩过的 asset
 * 无法让 onnxruntime 随机 seek，会直接加载失败。
 *
 * v1.9 起主链路改用 SENSEVOICE（单模型覆盖中/日/英，228MB）：
 * 它自带声学级语种识别，用同一批真人录音实测
 *   中文 CER 9.5%（原 Paraformer small 10.6%）
 *   日文 CER 10.0%（原 Zipformer 10.1%）
 *   英文 WER 11.6%（原 Vosk 22.4%）
 *   8 字以内短句语种判定 30/30 = 100%（过去靠文本形态猜，上限只有 87%，
 *   连「水二本」这种纯汉字日文都判不了）
 * 判语言从「先跑两个模型再比输出形态」变成「看模型给的 lang」，
 * 既准又快（自动模式过去要跑两次识别，现在一次）。
 */
class SherpaAsr(
    private val assets: AssetManager,
    private val kind: Kind,
) {
    enum class Kind { ZH_PARAFORMER, JA_TRANSDUCER, SENSEVOICE }

    /** lang 形如 "<|zh|>" / "<|ja|>"；空串或 <|nospeech|> 表示模型没给结论。 */
    data class Result(val text: String, val lang: String)

    private companion object {
        const val SAMPLE_RATE = 16000
        /** 短于 0.4 秒的段直接丢弃，避免噪声段白跑一次推理。 */
        const val MIN_SECONDS = 0.4f
        const val NUM_THREADS = 2
    }

    private var rec: OfflineRecognizer? = null
    private val lock = Any()
    private val minSamples = (SAMPLE_RATE * MIN_SECONDS).toInt()

    var ready = false
        private set

    fun load(): Boolean {
        synchronized(lock) {
            return try {
                val modelConfig = when (kind) {
                    Kind.ZH_PARAFORMER -> OfflineModelConfig(
                        paraformer = OfflineParaformerModelConfig(model = "asr/zh/model.int8.onnx"),
                        tokens = "asr/zh/tokens.txt",
                        numThreads = NUM_THREADS,
                        debug = false,
                    )

                    Kind.JA_TRANSDUCER -> OfflineModelConfig(
                        transducer = OfflineTransducerModelConfig(
                            encoder = "asr/ja/encoder-epoch-99-avg-1.int8.onnx",
                            decoder = "asr/ja/decoder-epoch-99-avg-1.onnx",
                            joiner = "asr/ja/joiner-epoch-99-avg-1.onnx",
                        ),
                        tokens = "asr/ja/tokens.txt",
                        numThreads = NUM_THREADS,
                        debug = false,
                    )

                    Kind.SENSEVOICE -> OfflineModelConfig(
                        senseVoice = OfflineSenseVoiceModelConfig(
                            model = "asr/sv/model.int8.onnx",
                            // auto：让模型自己判语种，这就是本版解决短句的依据
                            language = "auto",
                            useInverseTextNormalization = true,
                        ),
                        tokens = "asr/sv/tokens.txt",
                        numThreads = NUM_THREADS,
                        debug = false,
                    )
                }
                val cfg = OfflineRecognizerConfig(
                    featConfig = FeatureConfig(sampleRate = SAMPLE_RATE, featureDim = 80),
                    modelConfig = modelConfig,
                )
                rec = OfflineRecognizer(assetManager = assets, config = cfg)
                ready = true
                true
            } catch (e: Throwable) {
                rec = null
                ready = false
                false
            }
        }
    }

    /**
     * 识别一整段语音（调用方负责断句）。返回 null 表示模型不可用或音频过短；
     * 返回空串表示这段没识别出内容。
     *
     * OfflineRecognizer 本身可复用（每个 stream 独立），所以只建一个实例常驻，
     * 不必每句冷启动——这是相对旧 Vosk 实现省时间的另一处。
     */
    fun transcribe(audio: FloatArray): String? = transcribeEx(audio)?.text

    /** 识别并返回模型给的语种标签（SenseVoice 才有值，其余 kind 恒为空）。 */
    fun transcribeEx(audio: FloatArray): Result? {
        if (!ready || audio.size < minSamples) return null
        synchronized(lock) {
            val r = rec ?: return null
            return try {
                val stream = r.createStream()
                try {
                    stream.acceptWaveform(audio, SAMPLE_RATE)
                    r.decode(stream)
                    val res = r.getResult(stream)
                    Result(res.text.trim(), res.lang ?: "")
                } finally {
                    runCatching { stream.release() }
                }
            } catch (e: Throwable) {
                null
            }
        }
    }

    fun close() {
        synchronized(lock) {
            runCatching { rec?.release() }
            rec = null
            ready = false
        }
    }
}
