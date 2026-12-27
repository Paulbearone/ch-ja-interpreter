package com.jazh.interpreter

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.view.ViewGroup
import android.widget.LinearLayout
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import com.jazh.interpreter.databinding.ActivityMainBinding
import java.io.BufferedInputStream
import java.io.File
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.ThreadPoolExecutor
import java.util.concurrent.TimeUnit
import java.util.zip.ZipInputStream

class MainActivity : AppCompatActivity() {

    private lateinit var b: ActivityMainBinding
    private val ui = Handler(Looper.getMainLooper())

    /**
     * 单个识别+翻译线程。队列必须有界：识别一句约 2 秒，连续说话时如果无界排队，
     * 字幕会从"延迟 1.5 秒"慢慢漂成"延迟十几秒"，内存也一路涨。
     * 实时字幕宁可丢掉最旧的那句，也要保证看到的是刚说的话。
     */
    private val worker = ThreadPoolExecutor(
        1, 1, 0L, TimeUnit.MILLISECONDS,
        ArrayBlockingQueue(4),
        ThreadPoolExecutor.DiscardOldestPolicy(),
    )

    private var asrZh: VoskAsr? = null
    private var asrJa: VoskAsr? = null
    private var mtZhJa: MtEngine? = null
    private var mtJaZh: MtEngine? = null
    private lateinit var tts: TtsPlayer

    // 主线程负责赋值，worker 线程（handleSegment 里 mute）和采集线程要读，必须 volatile
    @Volatile
    private var cap: AudioCapture? = null

    @Volatile
    private var vad: VadSegmenter? = null

    /**
     * 专有名词术语表（assets/glossary.tsv）。
     * 小模型词表装不下专名，靠这张表在译后补注；读不到就退化成空表，不影响主流程。
     */
    private var terms: TermGuard = TermGuard.empty()

    private var ready = false
    private var running = false
    /** auto / zhja / jaja */
    private var mode = "auto"
    private var subtitleCount = 0
    /** 播报开关。worker 线程要读，所以缓存成字段，别直接碰 View。 */
    @Volatile
    private var ttsOn = true

    private val mtFiles = listOf(
        "encoder_model.onnx", "decoder_model.onnx", "sp_vocab.json", "vocab.json", "config.json"
    )

    private val askPermission =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) startIfReady() else toast("需要麦克风权限才能同传")
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        b = ActivityMainBinding.inflate(layoutInflater)
        setContentView(b.root)
        window.addFlags(android.view.WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        tts = TtsPlayer(this)
        // 引擎声称支持某语言，不代表语音包真的装了。等它合成失败再纠正并提示。
        tts.onTtsError = { lang, code ->
            val which = if (lang == "ja") "日语" else "中文"
            ui.post {
                val msg = "系统${which}语音合成失败（错误码 $code）：手机缺语音数据，" +
                        "请到「设置 → 文字转语音」里下载；字幕不受影响。"
                // 自测信息在 tvHint 上，不能被这条提示顶掉，只能追加
                val cur = b.tvHint.text?.toString().orEmpty()
                b.tvHint.text = if (cur.startsWith("中识别")) "$cur\n$msg" else msg
            }
        }
        bindUi()
        tts.init {
            ui.post {
                if (!tts.jaOk) {
                    b.tvHint.text = "系统未装日语语音包，日语播报会退回中文音色；可在「设置 → 文字转语音」里安装日语。"
                }
            }
        }
        prepareEngines()
    }

    private fun bindUi() {
        b.btnStart.setOnClickListener { toggle() }
        // 长按标题跑内置自测（用打包进来的两段语音，不依赖麦克风）
        b.tvTitle.setOnLongClickListener {
            selfTest()
            true
        }
        b.btnAuto.setOnClickListener { setMode("auto") }
        b.btnZhJa.setOnClickListener { setMode("zhja") }
        b.btnJaZh.setOnClickListener { setMode("jaja") }
        b.swTts.setOnCheckedChangeListener { _, checked ->
            ttsOn = checked
            if (!checked) tts.stop()
        }
        paintModeButtons()
    }

    private fun setMode(m: String) {
        if (running) {
            toast("请先停止再切换模式")
            return
        }
        mode = m
        paintModeButtons()
    }

    private fun paintModeButtons() {
        val on = ContextCompat.getColor(this, R.color.accent)
        val onText = ContextCompat.getColor(this, R.color.text)
        val offText = ContextCompat.getColor(this, R.color.text_dim)
        val panel = ContextCompat.getColor(this, R.color.panel)

        fun paint(tv: TextView, active: Boolean) {
            tv.setTextColor(if (active) onText else offText)
            val bg = ContextCompat.getDrawable(this, R.drawable.chip_bg)?.mutate()
            if (bg != null) {
                if (active) {
                    (bg as? android.graphics.drawable.GradientDrawable)?.setStroke(
                        2, on
                    )
                } else {
                    (bg as? android.graphics.drawable.GradientDrawable)?.setColor(panel)
                }
                tv.background = bg
            }
        }
        paint(b.btnAuto, mode == "auto")
        paint(b.btnZhJa, mode == "zhja")
        paint(b.btnJaZh, mode == "jaja")
    }

    // ---------------- 模型准备 ----------------

    private fun prepareEngines() {
        status("解包语音模型…")
        worker.execute {
            try {
                val cnDir = unzipAsset("vosk-cn.zip", File(filesDir, "vosk-cn"))
                val jaDir = unzipAsset("vosk-ja.zip", File(filesDir, "vosk-ja"))
                if (cnDir == null || jaDir == null) {
                    status("语音模型缺失，请重新安装")
                    return@execute
                }

                status("复制翻译模型…")
                val zhJaDir = File(filesDir, "mt/zh-ja")
                val jaZhDir = File(filesDir, "mt/ja-zh")
                copyAssets("mt/zh-ja", zhJaDir, mtFiles)
                copyAssets("mt/ja-zh", jaZhDir, mtFiles)

                status("加载识别模型…")
                asrZh = VoskAsr(cnDir.absolutePath).also {
                    if (!it.load()) {
                        status("中文识别模型加载失败")
                        return@execute
                    }
                }
                asrJa = VoskAsr(jaDir.absolutePath).also {
                    if (!it.load()) {
                        status("日语识别模型加载失败")
                        return@execute
                    }
                }

                status("加载翻译模型…")
                val tokZhJa = SpTokenizer.load(
                    File(zhJaDir, "sp_vocab.json"),
                    File(zhJaDir, "vocab.json"),
                    File(zhJaDir, "config.json"),
                )
                mtZhJa = MtEngine(zhJaDir, tokZhJa).also {
                    if (!it.load()) {
                        status("中译日模型加载失败")
                        return@execute
                    }
                }
                val tokJaZh = SpTokenizer.load(
                    File(jaZhDir, "sp_vocab.json"),
                    File(jaZhDir, "vocab.json"),
                    File(jaZhDir, "config.json"),
                )
                mtJaZh = MtEngine(jaZhDir, tokJaZh).also {
                    if (!it.load()) {
                        status("日译中模型加载失败")
                        return@execute
                    }
                }

                status("加载术语表…")
                terms = TermGuard.load(assets)

                ready = true
                status("就绪")
                ui.post { b.btnStart.isEnabled = true }
                if (intent?.getBooleanExtra("selftest", false) == true) {
                    ui.post { selfTest() }
                }
            } catch (e: Exception) {
                status("初始化失败：" + (e.message ?: e.javaClass.simpleName))
            }
        }
    }

    private fun copyAssets(assetDir: String, dest: File, names: List<String>) {
        dest.mkdirs()
        for (n in names) {
            val out = File(dest, n)
            if (out.exists() && out.length() > 1024) continue
            assets.open("$assetDir/$n").use { ins ->
                out.outputStream().use { ins.copyTo(it, 1 shl 16) }
            }
        }
    }

    /** 解压 assets 里的 Vosk 模型，返回真正的模型目录。 */
    private fun unzipAsset(assetName: String, destDir: File): File? {
        val marker = File(destDir, ".unpacked")
        if (marker.exists()) {
            val found = findVoskDir(destDir)
            if (found != null) return found
        }
        destDir.mkdirs()
        try {
            assets.open(assetName).use { raw ->
                ZipInputStream(BufferedInputStream(raw)).use { zis ->
                    var entry = zis.nextEntry
                    while (entry != null) {
                        val name = entry.name
                        val out = File(destDir, name)
                        if (!out.canonicalPath.startsWith(destDir.canonicalPath)) {
                            zis.closeEntry()
                            entry = zis.nextEntry
                            continue
                        }
                        if (entry.isDirectory) {
                            out.mkdirs()
                        } else {
                            out.parentFile?.mkdirs()
                            out.outputStream().use { zis.copyTo(it, 1 shl 16) }
                        }
                        zis.closeEntry()
                        entry = zis.nextEntry
                    }
                }
            }
        } catch (e: Exception) {
            return null
        }
        marker.writeText("ok")
        return findVoskDir(destDir)
    }

    /** Vosk 模型目录里一定有 conf 和 am。 */
    private fun findVoskDir(root: File): File? {
        if (File(root, "conf").isDirectory) return root
        val kids = root.listFiles() ?: return null
        for (k in kids) {
            if (k.isDirectory) {
                if (File(k, "conf").isDirectory) return k
                val deeper = k.listFiles()
                if (deeper != null) {
                    for (d in deeper) {
                        if (d.isDirectory && File(d, "conf").isDirectory) return d
                    }
                }
            }
        }
        return null
    }

    // ---------------- 同传主循环 ----------------

    private fun toggle() {
        if (running) stopRun() else askAndStart()
    }

    private fun askAndStart() {
        if (!ready) {
            toast("模型还在准备，请稍等")
            return
        }
        val ok = ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) ==
                PackageManager.PERMISSION_GRANTED
        if (ok) startRun() else askPermission.launch(Manifest.permission.RECORD_AUDIO)
    }

    private fun startIfReady() {
        if (ready) startRun()
    }

    private fun startRun() {
        if (running) return
        val v = VadSegmenter(sampleRate = 16000)
        vad = v
        val c = AudioCapture(onChunk = { chunk ->
            val seg = v.push(chunk)
            if (seg != null) worker.execute { handleSegment(seg) }
        })
        cap = c
        if (!c.start()) {
            toast("麦克风启动失败")
            return
        }
        running = true
        b.btnStart.text = "停止"
        status("同传中…")
        lowLevelSince = 0L
        b.tvHint.text = ""
        ui.removeCallbacks(levelTicker)
        ui.post(levelTicker)
    }

    private fun stopRun() {
        if (!running) return
        running = false
        cap?.let {
            it.stop()
            vad?.flush()?.let { seg -> worker.execute { handleSegment(seg) } }
        }
        cap = null
        vad = null
        tts.stop()
        b.btnStart.text = "开始同传"
        status("已停止")
        ui.removeCallbacks(levelTicker)
        b.pbLevel.progress = 0
        lowLevelSince = 0L
    }

    private var lowLevelSince = 0L

    /**
     * 每 250ms 刷新麦克风电平。
     * 电平条是给人看的：没声音时它不动，就说明问题在麦克风而不是识别。
     */
    private val levelTicker = object : Runnable {
        override fun run() {
            val c = cap
            if (c == null || !running) {
                b.pbLevel.progress = 0
                return
            }
            if (c.muted) {
                // 正在播报，采集被主动屏蔽，此时电平没有参考意义
                b.pbLevel.progress = 0
                lowLevelSince = 0L
            } else {
                val rms = c.lastRms
                val db = if (rms <= 1e-5f) -100.0 else 20.0 * kotlin.math.log10(rms.toDouble())
                b.pbLevel.progress = (((db + 70.0) / 60.0) * 100.0).toInt().coerceIn(0, 100)
                if (rms < 0.0008f) {
                    if (lowLevelSince == 0L) lowLevelSince = System.currentTimeMillis()
                    if (System.currentTimeMillis() - lowLevelSince > 5000 &&
                        b.tvHint.text.isNullOrEmpty()
                    ) {
                        b.tvHint.text = "麦克风几乎没收到声音：请检查是否静音、手机壳是否挡住麦克风、" +
                                "系统设置里本应用的录音权限是否被关。"
                    }
                } else {
                    lowLevelSince = 0L
                    if (b.tvHint.text?.startsWith("麦克风几乎没收到") == true) b.tvHint.text = ""
                }
            }
            ui.postDelayed(this, 250)
        }
    }

    private fun handleSegment(seg: FloatArray) {
        val zh = asrZh ?: return
        val ja = asrJa ?: return
        val t0 = System.currentTimeMillis()

        var srcLang = "zh"
        var srcText: String? = null

        when (mode) {
            "zhja" -> srcText = zh.transcribe(seg)
            "jaja" -> {
                srcText = ja.transcribe(seg)
                srcLang = "ja"
            }
            else -> {
                srcText = zh.transcribe(seg)
                if (srcText != null && kanaRatio(srcText) > 0.25f) {
                    val alt = ja.transcribe(seg)
                    if (!alt.isNullOrBlank()) {
                        srcText = alt
                        srcLang = "ja"
                    }
                }
                if (srcText.isNullOrBlank()) {
                    val alt = ja.transcribe(seg)
                    if (!alt.isNullOrBlank()) {
                        srcText = alt
                        srcLang = "ja"
                    }
                }
            }
        }

        val text = srcText?.let { squeezeCjkSpaces(it.trim()) }
        if (text.isNullOrEmpty()) {
            ui.post {
                b.tvHint.text = "听到了声音，但没识别出文字：靠近一点、说慢一点，或在嘈杂环境换个位置。"
            }
            return
        }

        val engine = if (srcLang == "zh") mtZhJa else mtJaZh
        val raw = engine?.translate(text) ?: return
        // 必须在 translate 之后立刻读，下一次翻译会把它覆盖掉
        val unk = engine.lastUnkCount
        var out = postProcess(srcLang, text, raw)
        out = if (srcLang == "ja") terms.fixJaToZh(text, out) else terms.fixZhToJa(text, out)
        val tgtLang = if (srcLang == "zh") "ja" else "zh"
        val cost = System.currentTimeMillis() - t0

        // 缺字提示只上字幕，不进播报：读出来会被 TTS 念成「缺字三」
        val shown = if (unk > 0) "$out  ⟨缺 $unk 字⟩" else out

        ui.post {
            addSubtitle(srcLang, text, shown, cost)
            status("同传中 · 本句 ${cost}ms")
        }

        if (ttsOn) {
            val c = cap
            c?.muted = true
            // 兜底复位：某些 TTS 引擎在语音包缺失时不回调 onDone，麦克风会被永久静音
            val unlock = Runnable { c?.muted = false }
            ui.postDelayed(unlock, 12000)
            tts.speak(out, tgtLang) {
                ui.removeCallbacks(unlock)
                c?.muted = false
            }
        }
    }

    /**
     * 小模型没有上下文提示词可用，只能在明确触发的场合纠一下。
     * 日语的「試験」在医疗器械/工业语境里是试验、测试，不是考试；
     * 只有原文真的出现「試験」时才替换，避免误改普通对话。
     */
    private fun postProcess(srcLang: String, src: String, dst: String): String {
        var s = dst
        if (srcLang == "ja" && src.contains("試験")) {
            s = s.replace("考试", "试验")
        }
        return s
    }

    // ---------------- 内置自测 ----------------

    /**
     * 用打包进 assets/test 的两段语音跑完整链路，验证识别与翻译。
     * 长按标题触发，也可以 adb am start --ez selftest true。
     */
    private fun selfTest() {
        if (!ready) {
            toast("模型还在准备")
            return
        }
        if (running) {
            toast("请先停止同传再自测")
            return
        }
        toast("自测开始")
        status("自测中…")
        worker.execute {
            try {
                val zhAudio = readWavAsset("zh.wav")
                val jaAudio = readWavAsset("ja.wav")
                if (zhAudio.isEmpty() || jaAudio.isEmpty()) {
                    ui.post { b.tvHint.text = "自测音频缺失" }
                    return@execute
                }

                val t0 = System.currentTimeMillis()
                val zhText = asrZh?.transcribe(zhAudio)?.let { squeezeCjkSpaces(it.trim()) }
                val t1 = System.currentTimeMillis()
                val zhToJa0 = zhText?.let { mtZhJa?.translate(it) }
                val unkZh = mtZhJa?.lastUnkCount ?: 0
                val zhToJa = if (zhText != null && zhToJa0 != null) {
                    terms.fixZhToJa(zhText, zhToJa0)
                } else {
                    zhToJa0
                }
                val t2 = System.currentTimeMillis()

                val jaText = asrJa?.transcribe(jaAudio)?.let { squeezeCjkSpaces(it.trim()) }
                val t3 = System.currentTimeMillis()
                val jaToZh0 = jaText?.let { mtJaZh?.translate(it) }
                val unkJa = mtJaZh?.lastUnkCount ?: 0
                val jaToZh = if (jaText != null && jaToZh0 != null) {
                    terms.fixJaToZh(jaText, postProcess("ja", jaText, jaToZh0))
                } else {
                    jaToZh0
                }
                val t4 = System.currentTimeMillis()

                // 术语表自检：先看加载了多少条，再用两句构造样例验证「漏译才补注」的判定
                println("TermGuard 术语表 ${terms.size} 条")
                println("TermGuard A: " + terms.fixJaToZh("トヨタ自動車の治験を開始します", "开始临床试验"))
                println("TermGuard B: " + terms.fixJaToZh("厚生労働省の承認申請", "提交申请"))

                ui.post {
                    addSubtitle("zh", zhText ?: "(中文识别失败)", zhToJa ?: "(翻译失败)", 0)
                    addSubtitle("ja", jaText ?: "(日语识别失败)", jaToZh ?: "(翻译失败)", 0)
                    val msg = "中识别 ${t1 - t0}ms · 中译日 ${t2 - t1}ms | 日识别 ${t3 - t2}ms · 日译中 ${t4 - t3}ms" +
                            "\nunk：中译日 $unkZh ／ 日译中 $unkJa · 术语表 ${terms.size} 条"
                    b.tvHint.text = msg + "\nTTS：中文" +
                            (if (tts.zhOk) "可用" else "缺失") + "／日语" +
                            (if (tts.jaOk) "可用" else "缺失")
                    status("自测完成")
                    // 真播一句，验证 TTS 引擎确实能出声（听不到也没关系，看日志）
                    jaToZh?.let { tts.speak(it, "zh") {} }
                }
            } catch (e: Exception) {
                ui.post {
                    b.tvHint.text = "自测异常：" + (e.message ?: e.javaClass.simpleName)
                    status("自测异常")
                }
            }
        }
    }

    /** 读 assets/test 下的 16k 单声道 WAV，转成 -1..1 的 float。 */
    private fun readWavAsset(name: String): FloatArray {
        assets.open("test/$name").use { ins ->
            val b = ins.readBytes()
            if (b.size < 44) return FloatArray(0)
            var off = 12
            while (off + 8 <= b.size) {
                val id = String(b, off, 4, Charsets.US_ASCII)
                val size = (b[off + 4].toInt() and 0xFF) or
                        ((b[off + 5].toInt() and 0xFF) shl 8) or
                        ((b[off + 6].toInt() and 0xFF) shl 16) or
                        ((b[off + 7].toInt() and 0xFF) shl 24)
                if (id == "data") {
                    val start = off + 8
                    val n = minOf(size, b.size - start) / 2
                    val out = FloatArray(n)
                    for (i in 0 until n) {
                        val lo = b[start + i * 2].toInt() and 0xFF
                        val hi = b[start + i * 2 + 1].toInt() and 0xFF
                        out[i] = (((hi shl 8) or lo).toShort()).toFloat() / 32768f
                    }
                    return out
                }
                off += 8 + size + (size and 1)
            }
        }
        return FloatArray(0)
    }

    /**
     * Vosk 输出的中日文是用空格把词隔开的（"下个月 的 检测 安排"）。
     * 这些空格必须去掉再送去翻译：分词器会把空格当成词边界，
     * 每个字/词被切成孤立 token，译文会明显劣化（实测"安排"被译成 check-in）。
     * 只删中日文之间的空格，拉丁字母和数字之间的保留。
     */
    private fun squeezeCjkSpaces(s: String): String {
        if (s.indexOf(' ') < 0) return s
        val sb = StringBuilder(s.length)
        for (i in s.indices) {
            val c = s[i]
            if (c == ' ') {
                val prev = if (i > 0) s[i - 1] else ' '
                val next = if (i + 1 < s.length) s[i + 1] else ' '
                if (isCjkLike(prev) && isCjkLike(next)) continue
            }
            sb.append(c)
        }
        return sb.toString()
    }

    private fun isCjkLike(c: Char): Boolean =
        c in '\u3040'..'\u30ff' ||   // 假名
                c in '\u3400'..'\u4dbf' ||   // 扩展 A
                c in '\u4e00'..'\u9fff' ||   // 汉字
                c in '\uf900'..'\ufaff' ||   // 兼容汉字
                c in '\u3000'..'\u303f' ||   // 中文标点
                c in '\uff00'..'\uffef'      // 全角

    private fun kanaRatio(s: String): Float {
        if (s.isEmpty()) return 0f
        var k = 0
        for (ch in s) {
            if (ch in '\u3040'..'\u30ff') k++
        }
        return k.toFloat() / s.length
    }

    // ---------------- 界面 ----------------

    private fun addSubtitle(srcLang: String, src: String, dst: String, cost: Long) {
        val dp = resources.displayMetrics.density
        fun px(v: Int) = (v * dp).toInt()

        val card = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(px(14), px(10), px(14), px(12))
            background = ContextCompat.getDrawable(this@MainActivity, R.drawable.card_bg)
        }
        val lp = LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT
        )
        lp.bottomMargin = px(8)
        card.layoutParams = lp

        val tag = TextView(this).apply {
            text = "【${if (srcLang == "zh") "中" else "日"}】$src"
            textSize = 12.5f
            setTextColor(ContextCompat.getColor(this@MainActivity, R.color.text_dim))
            setLineSpacing(px(2).toFloat(), 1f)
        }
        val trans = TextView(this).apply {
            text = dst
            textSize = 18f
            setTextColor(ContextCompat.getColor(this@MainActivity, R.color.text))
            setLineSpacing(px(3).toFloat(), 1f)
            setPadding(0, px(6), 0, 0)
        }
        card.addView(tag)
        card.addView(trans)
        b.subtitleBox.addView(card)
        subtitleCount++

        while (subtitleCount > 80 && b.subtitleBox.childCount > 0) {
            b.subtitleBox.removeViewAt(0)
            subtitleCount--
        }
        b.scrollSubtitles.post { b.scrollSubtitles.fullScroll(android.view.View.FOCUS_DOWN) }
    }

    private fun status(s: String) {
        ui.post { b.tvStatus.text = s }
    }

    private fun toast(s: String) {
        ui.post { android.widget.Toast.makeText(this, s, android.widget.Toast.LENGTH_SHORT).show() }
    }

    override fun onDestroy() {
        super.onDestroy()
        try {
            stopRun()
        } catch (_: Exception) {
        }
        try {
            tts.release()
        } catch (_: Exception) {
        }
        asrZh?.close()
        asrJa?.close()
        mtZhJa?.close()
        mtJaZh?.close()
        worker.shutdownNow()
    }
}
