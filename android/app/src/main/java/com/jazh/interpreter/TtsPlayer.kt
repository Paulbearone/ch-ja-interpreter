package com.jazh.interpreter

import android.content.Context
import android.os.Bundle
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import java.util.Locale
import java.util.concurrent.atomic.AtomicInteger

/**
 * 系统 TTS 播报。中日各用一个实例，避免频繁切换语言的初始化开销。
 * 日语音色取决于手机里装的语音包，没有就退回中文音色并把 jaOk 置 false，
 * 界面据此提示用户去系统设置里装日语语音。
 */
class TtsPlayer(private val ctx: Context) {

    private var zh: TextToSpeech? = null
    private var ja: TextToSpeech? = null

    @Volatile
    var zhOk = false
        private set
    @Volatile
    var jaOk = false
        private set

    private val seq = AtomicInteger(0)
    private var onIdle: (() -> Unit)? = null
    private var currentLang: String? = null

    /** 真正合成失败时回调（语音数据缺失等）。引擎声称支持不代表装好了语音包。 */
    var onTtsError: ((String?, Int) -> Unit)? = null

    fun init(onReady: () -> Unit) {
        var pending = 2
        fun done() {
            pending -= 1
            if (pending == 0) onReady()
        }

        zh = TextToSpeech(ctx) { status ->
            if (status == TextToSpeech.SUCCESS) {
                val r = zh?.setLanguage(Locale.SIMPLIFIED_CHINESE)
                zhOk = r != TextToSpeech.LANG_MISSING_DATA && r != TextToSpeech.LANG_NOT_SUPPORTED
                zh?.setSpeechRate(1.15f)
                zh?.setOnUtteranceProgressListener(listener)
            }
            done()
        }

        ja = TextToSpeech(ctx) { status ->
            if (status == TextToSpeech.SUCCESS) {
                val r = ja?.setLanguage(Locale.JAPANESE)
                jaOk = r != TextToSpeech.LANG_MISSING_DATA && r != TextToSpeech.LANG_NOT_SUPPORTED
                ja?.setSpeechRate(1.08f)
                ja?.setOnUtteranceProgressListener(listener)
            }
            done()
        }
    }

    private val listener = object : UtteranceProgressListener() {
        override fun onStart(utteranceId: String?) {}
        override fun onDone(utteranceId: String?) {
            onIdle?.invoke()
        }

        @Deprecated("旧接口，仍需实现")
        override fun onError(utteranceId: String?) {
            handleError(-1)
        }

        override fun onError(utteranceId: String?, errorCode: Int) {
            handleError(errorCode)
        }
    }

    private fun handleError(code: Int) {
        val lang = currentLang
        if (lang == "ja") jaOk = false else if (lang == "zh") zhOk = false
        onTtsError?.invoke(lang, code)
        onIdle?.invoke()
    }

    /** 播报一句译文。lang 传 "ja" 或 "zh"。 */
    fun speak(text: String, lang: String, idle: () -> Unit) {
        val body = text.trim()
        if (body.isEmpty()) {
            idle()
            return
        }
        val useJa = lang == "ja"
        val engine = if (useJa) (if (jaOk) ja else zh) else (if (zhOk) zh else ja)
        if (engine == null) {
            idle()
            return
        }
        onIdle = idle
        currentLang = lang
        val id = "u${seq.incrementAndGet()}"
        val params = Bundle()
        val r = engine.speak(body, TextToSpeech.QUEUE_FLUSH, params, id)
        if (r != TextToSpeech.SUCCESS) {
            onIdle = null
            idle()
        }
    }

    /** 播报前的等待：让调用方先关麦。 */
    fun stop() {
        try {
            zh?.stop()
        } catch (_: Exception) {
        }
        try {
            ja?.stop()
        } catch (_: Exception) {
        }
    }

    fun release() {
        try {
            zh?.shutdown()
        } catch (_: Exception) {
        }
        try {
            ja?.shutdown()
        } catch (_: Exception) {
        }
        zh = null
        ja = null
    }
}
