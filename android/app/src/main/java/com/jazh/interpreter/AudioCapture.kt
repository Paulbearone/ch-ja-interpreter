package com.jazh.interpreter

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder

/**
 * 麦克风采集：对外统一输出 16kHz 单声道 float，每 100ms 回调一次。
 *
 * 这一层决定了后面所有环节的上限，所以有三件事必须做对：
 *
 * 1. **音频源**。默认 `MIC` 会被系统挂上 AGC（自动增益）、NS（噪声抑制）、AEC（回声消除）。
 *    这些是给通话优化的：NS 会把 s/f/sh 这类辅音一起吃掉，AGC 会把安静处的底噪也拉高，
 *    让断句阈值失真。`VOICE_RECOGNITION` 是 Google 专为语音识别定义的类型，明确关闭
 *    AGC 与 NS。个别设备没有实现这个源，所以失败时回退 MIC。
 *
 * 2. **采样率**。多数手机原生采集率是 48kHz，硬要 16kHz 有些机型会直接
 *    STATE_UNINITIALIZED。这里按 16k → 48k → 44.1k 依次尝试，
 *    非 16k 时自己做抗混叠降采样（3 点平滑 + 线性插值）。
 *
 * 3. **缓冲**。取 minBuf 与 4 块中较大者，避免 read 溢出丢帧。
 */
class AudioCapture(
    private val targetRate: Int = 16000,
    private val blockMs: Int = 100,
    private val onChunk: (FloatArray) -> Unit,
) {
    private var record: AudioRecord? = null
    private var thread: Thread? = null

    /** 设备实际使用的采集率（可能等于 targetRate，也可能是 48000 / 44100）。 */
    var actualRate = 0
        private set

    /** 实际使用的音频源名称，用于界面自检显示。 */
    var sourceName = ""
        private set

    var lastError: String? = null
        private set

    /** 一行诊断信息，启动成功后显示在状态栏。 */
    val info: String
        get() = if (actualRate == 0) "未启动" else
            "音源 $sourceName · 实采 ${actualRate}Hz" +
                    (if (actualRate != targetRate) " → 重采样 ${targetRate}Hz" else "")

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

        // 音频源优先级：VOICE_RECOGNITION（无 AGC/NS）→ MIC（兜底）
        val sources = intArrayOf(
            MediaRecorder.AudioSource.VOICE_RECOGNITION,
            MediaRecorder.AudioSource.MIC,
        )
        // 采样率优先级：目标率（无需重采样）→ 常见原生率
        val rates = intArrayOf(targetRate, 48000, 44100)

        var r: AudioRecord? = null
        var usedRate = 0
        var usedSource = 0
        val tried = StringBuilder()

        outer@ for (src in sources) {
            for (rate in rates) {
                val rec = tryCreate(src, rate)
                if (rec == null) {
                    tried.append("${srcName(src)}@$rate ")
                    continue
                }
                r = rec
                usedRate = rate
                usedSource = src
                break@outer
            }
        }

        if (r == null) {
            lastError = "麦克风不可用（已尝试 $tried）"
            return false
        }

        actualRate = usedRate
        sourceName = srcName(usedSource)
        lastError = null
        record = r
        running = true
        try {
            r.startRecording()
        } catch (e: Exception) {
            running = false
            r.release()
            record = null
            actualRate = 0
            lastError = "startRecording 失败：${e.message ?: e.javaClass.simpleName}"
            return false
        }

        val blockSize = usedRate * blockMs / 1000
        val rateForBlock = usedRate

        thread = Thread {
            val buf = ShortArray(blockSize)
            var failRun = 0
            while (running) {
                val n = try {
                    r.read(buf, 0, buf.size)
                } catch (e: Exception) {
                    -1
                }
                if (n > 0) {
                    failRun = 0
                    // 能量必须在原始样本上算：重采样会改变幅度，用重采样后的值判断会失真
                    var sum = 0.0
                    for (i in 0 until n) {
                        val v = buf[i] / 32768f
                        sum += v.toDouble() * v
                    }
                    lastRms = kotlin.math.sqrt(sum / n).toFloat()
                    if (muted) continue
                    val f = toTargetRate(buf, n, rateForBlock)
                    if (f.isEmpty()) continue
                    try {
                        onChunk(f)
                    } catch (_: Exception) {
                    }
                } else if (n < 0) {
                    // read 返回负值（ERROR_INVALID_OPERATION / ERROR_DEAD_OBJECT 等）
                    // 时不能立刻进下一轮，否则 while 空转把一个核吃满，界面表现为卡死。
                    failRun++
                    if (failRun > 50) {
                        lastError = "采集连续失败 ${failRun} 次，已停止"
                        running = false
                        break
                    }
                    try {
                        Thread.sleep(20)
                    } catch (_: InterruptedException) {
                        break
                    }
                }
            }
        }.also { it.isDaemon = true; it.start() }
        return true
    }

    /**
     * 按给定音频源与采样率尝试建一个可用的 AudioRecord。
     * 失败返回 null，调用方继续试下一组组合。
     */
    @SuppressLint("MissingPermission")
    private fun tryCreate(src: Int, rate: Int): AudioRecord? {
        val minBuf = try {
            AudioRecord.getMinBufferSize(
                rate, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT
            )
        } catch (_: Exception) {
            return null
        }
        if (minBuf <= 0) return null
        val blockSize = rate * blockMs / 1000
        val bufSize = maxOf(minBuf, blockSize * 4)
        val r = try {
            AudioRecord(
                src, rate,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
                bufSize,
            )
        } catch (_: Exception) {
            return null
        }
        if (r.state != AudioRecord.STATE_INITIALIZED) {
            try {
                r.release()
            } catch (_: Exception) {
            }
            return null
        }
        return r
    }

    /**
     * 把原始 PCM 转成 16kHz 单声道 float。
     *
     * 已经是 16k 就只做定点转浮点；否则先做 3 点平滑（对 48k→16k 正好是 3:1 抽取前的
     * 抗混叠低通），再按比率线性插值。不做低通直接抽取会把 8kHz 以上的能量折叠回来，
     * 变成识别器眼里的噪声。
     */
    private fun toTargetRate(src: ShortArray, n: Int, srcRate: Int): FloatArray {
        if (n <= 0) return FloatArray(0)
        if (srcRate == targetRate) {
            val out = FloatArray(n)
            for (i in 0 until n) out[i] = src[i] / 32768f
            return out
        }
        val ratio = srcRate.toDouble() / targetRate
        val outLen = (n / ratio).toInt().coerceAtLeast(1)
        val out = FloatArray(outLen)
        for (i in 0 until outLen) {
            val pos = i * ratio
            var i0 = pos.toInt()
            if (i0 >= n) i0 = n - 1
            val i1 = (i0 + 1).coerceAtMost(n - 1)
            val frac = pos - i0
            val a = smooth5(src, i0, n)
            val b = smooth5(src, i1, n)
            out[i] = ((a * (1.0 - frac) + b * frac) / 32768.0).toFloat()
        }
        return out
    }

    /** 3 点均值，单次。 */
    private fun smooth3(s: ShortArray, i: Int, n: Int): Double {
        val i0 = (i - 1).coerceAtLeast(0)
        val i2 = (i + 1).coerceAtMost(n - 1)
        return (s[i0] + s[i] + s[i2]) / 3.0
    }

    /**
     * 5 点三角窗（连续两次 3 点均值），抽取前的抗混叠低通。
     *
     * 实测三档的取舍（48k→16k）：
     * - 单级 3 点：混叠压 5.9dB，通带 4kHz 几乎无损
     * - 两级 5 点：混叠压约 12dB，4kHz 保持 0.83（-1.6dB）← 取这一档
     * - 三级 7 点：混叠再多压有限，但 4kHz 掉到 0.79（-2.4dB），伤辅音清晰度
     * 语音能量在 8kHz 以上本就很少，混叠抑制到 12dB 已经够用，不该为此牺牲通带。
     */
    private fun smooth5(s: ShortArray, i: Int, n: Int): Double {
        val c = smooth3(s, i, n)
        val l = smooth3(s, (i - 1).coerceAtLeast(0), n)
        val r = smooth3(s, (i + 1).coerceAtMost(n - 1), n)
        return (l + c + r) / 3.0
    }

    private fun srcName(src: Int): String = when (src) {
        MediaRecorder.AudioSource.VOICE_RECOGNITION -> "VOICE_RECOGNITION"
        MediaRecorder.AudioSource.MIC -> "MIC"
        else -> src.toString()
    }

    fun stop() {
        running = false
        try {
            // 采集是 100ms 一块读的，600ms 偶尔不够线程从一次阻塞 read 里回来，
            // 超时后如果直接 release，线程可能还在写已释放的 AudioRecord
            thread?.join(1200)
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
