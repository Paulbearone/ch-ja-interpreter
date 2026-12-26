package com.jazh.interpreter

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder

/**
 * 麦克风采集：16kHz 单声道，每 100ms 回调一次 float 数据。
 * 播放译文期间可以设置 mute，避免把自己的播报又听回去。
 */
class AudioCapture(
    private val sampleRate: Int = 16000,
    private val blockMs: Int = 100,
    private val onChunk: (FloatArray) -> Unit,
) {
    private var record: AudioRecord? = null
    private var thread: Thread? = null

    @Volatile
    var running = false
        private set

    /** 为 true 时丢弃采集数据（正在播放译文）。 */
    @Volatile
    var muted = false

    @Volatile
    var lastRms = 0f
        private set

    @SuppressLint("MissingPermission")
    fun start(): Boolean {
        if (running) return true
        val minBuf = AudioRecord.getMinBufferSize(
            sampleRate, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT
        )
        if (minBuf <= 0) return false
        val blockSize = sampleRate * blockMs / 1000
        val bufSize = maxOf(minBuf, blockSize * 4)

        val r = AudioRecord(
            MediaRecorder.AudioSource.MIC,
            sampleRate,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
            bufSize,
        )
        if (r.state != AudioRecord.STATE_INITIALIZED) {
            r.release()
            return false
        }
        record = r
        running = true
        try {
            r.startRecording()
        } catch (e: Exception) {
            running = false
            r.release()
            record = null
            return false
        }

        thread = Thread {
            val buf = ShortArray(blockSize)
            while (running) {
                val n = try {
                    r.read(buf, 0, buf.size)
                } catch (e: Exception) {
                    -1
                }
                if (n > 0) {
                    var sum = 0.0
                    for (i in 0 until n) {
                        val v = buf[i] / 32768f
                        sum += v.toDouble() * v
                    }
                    lastRms = kotlin.math.sqrt(sum / n).toFloat()
                    if (muted) continue
                    val f = FloatArray(n)
                    for (i in 0 until n) f[i] = buf[i] / 32768f
                    try {
                        onChunk(f)
                    } catch (_: Exception) {
                    }
                }
            }
        }.also { it.isDaemon = true; it.start() }
        return true
    }

    fun stop() {
        running = false
        try {
            thread?.join(600)
        } catch (_: Exception) {
        }
        thread = null
        record?.let {
            try {
                it.stop()
            } catch (_: Exception) {
            }
            try {
                it.release()
            } catch (_: Exception) {
            }
        }
        record = null
    }
}
