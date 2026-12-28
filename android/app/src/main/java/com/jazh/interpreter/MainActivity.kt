package com.jazh.interpreter

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.view.View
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

    private var asr: SherpaAsr? = null
    private var mtZhJa: MtEngine? = null
    private var mtJaZh: MtEngine? = null
    private var phrases: PhraseBook? = null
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

    // 用户用「这句是日语」纠正过之后，接下来 60 秒按该语言处理。
    // 短句（<8 字）无法靠输出形态判语言，这是唯一的可靠兜底。
    @Volatile private var lockLang: String? = null
    @Volatile private var lockUntil = 0L

    private var subtitleCount = 0

    /**
     * 上一句上过屏的原文与时间。
     *
     * VAD 在句尾停顿、播报静音、扬声器回声这几种情况下，会把同一段话切出两次，
     * 实测界面上就出现两条一模一样的「明天我开会，后天回。」，一条红、一条也红，
     * 用户会觉得软件在重复瞎译。2.5 秒内高度相似的句子直接合并，不再翻译。
     */
    private var lastSrc = ""
    private var lastSrcAt = 0L

    /** 已经提示过语音合成失败的语言，避免连续播报时把提示区刷成一串重复黄字。 */
    private val warnedTts = HashSet<String>(2)

    /** 播报开关。worker 线程要读，所以缓存成字段，别直接碰 View。 */
    @Volatile
    private var ttsOn = true

    /**
     * 回译校验开关（默认开）。
     * 关掉能省掉一次反向推理（约 250~450ms/句），但也就失去了"这句是不是译错了"的唯一信号。
     * v2.0 新增：每句译文都会用反向模型译回源语言，与原句比对打分。
     */
    @Volatile
    private var checkOn = true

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
            val key = lang ?: "?"
            val which = if (key == "ja") "日语" else "中文"
            ui.post {
                // 同一种语言的失败只提示一次：连续播报时会把 tvHint 刷满同样的黄字
                if (warnedTts.add(key)) {
                    val msg = "系统${which}语音合成失败（错误码 $code）：手机缺语音数据，" +
                            "请到「设置 → 文字转语音」里下载；字幕不受影响。"
                    // 自测信息在 tvHint 上，不能被这条提示顶掉，只能追加
                    val cur = b.tvHint.text?.toString().orEmpty()
                    b.tvHint.text = if (cur.startsWith("中识别")) "$cur\n$msg" else msg
                }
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
        b.swBack.setOnCheckedChangeListener { _, checked ->
            checkOn = checked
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
        status("准备语音模型…")
        worker.execute {
            try {
                status("复制翻译模型…")
                val zhJaDir = File(filesDir, "mt/zh-ja")
                val jaZhDir = File(filesDir, "mt/ja-zh")
                copyAssets("mt/zh-ja", zhJaDir, mtFiles)
                copyAssets("mt/ja-zh", jaZhDir, mtFiles)

                status("加载识别模型…")
                // SenseVoice 单模型：中/日/英一个文件，自带声学级语种识别。
                // 直接从 assets 读，不解压：sherpa-onnx 支持 AssetManager 直读。
                asr = SherpaAsr(assets, SherpaAsr.Kind.SENSEVOICE).also {
                    if (!it.load()) {
                        status("识别模型加载失败")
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
                // 高频短句对照表：小模型在孤立短语上会稳定译错（ありがとう→苍苍苍），
                // 日常场景靠这张表兜住，模型只管长句
                phrases = PhraseBook.load(assets, "phrase_zh_ja.tsv")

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
            // 把失败原因带出来：只显示「麦克风启动失败」用户无从判断是权限、被占用还是设备不支持
            toast(c.lastError ?: "麦克风启动失败")
            return
        }
        println("AudioCapture: " + c.info)
        running = true
        b.btnStart.text = "停止"
        status("同传中 · ${c.actualRate / 1000}k ${c.sourceName}")
        if (c.actualRate != 16000) {
            b.tvHint.text = "本机麦克风原生采样率 ${c.actualRate}Hz，已内部重采样到 16kHz 供识别使用。"
        }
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
        val rec = asr ?: return
        val t0 = System.currentTimeMillis()

        var srcLang = "zh"
        var srcText: String? = null
        // 方向纠正候选（判成中文但文本里假名很多 → 几乎肯定是日语）
        var altJaText: String? = null

        when (mode) {
            "zhja" -> srcText = rec.transcribe(seg)
            "jaja" -> {
                srcText = rec.transcribe(seg)
                srcLang = "ja"
            }
            else -> {
                // 自动判定：直接读模型给的 lang（声学级语种识别）。
                //
                // v1.9 换 SenseVoice 单模型后，判语言从「跑两个模型再比输出形态」
                // 变成「看模型自己给的标签」，因此不再有 8 字以内短句判不出的问题：
                // 用中日各 15 条日常短句实测，LID 30/30 = 100%，
                // 连「水二本」这种纯汉字日文、以及过去被音译成「アディカート」的
                // 「ありがとう」都判对且识别正确。
                //
                // 模型没给结论（空串 / <|nospeech|>）时，才退回文本形态兜底。
                val r = rec.transcribeEx(seg)
                val t = r?.text?.trim().orEmpty()
                val lang = r?.lang ?: ""
                if (t.isNotEmpty()) {
                    srcText = t
                    val locked = if (System.currentTimeMillis() < lockUntil) lockLang else null
                    srcLang = when {
                        lang.contains("ja") -> "ja"
                        lang.contains("zh") -> "zh"
                        // 用户刚纠正过：短句沿用他的选择
                        locked != null -> locked
                        looksJapanese(t) -> "ja"
                        else -> "zh"
                    }
                }
            }
        }

        val textRaw = srcText?.let { squeezeCjkSpaces(it.trim()) }
        // ASR 复述压缩：「明天我会开两开两天会」这种叠字是识别断点重复造成的，
        // 原样喂给翻译模型会直接译成「二日間、また翌日」之类的怪句（实测 13% 分）。
        // 先把相邻重复片段折叠掉，模型看到的是干净句子。
        val text = textRaw?.let { collapseRepeat(it) }
        val asrFixed = textRaw != null && text != null && text != textRaw
        if (text.isNullOrEmpty()) {
            ui.post {
                b.tvHint.text = "听到了声音，但没识别出文字：靠近一点、说慢一点，或在嘈杂环境换个位置。"
            }
            return
        }
        // 空段或一声咳嗽常被解码成「.」「D。」「」」这种碎片，上去就是一条废字幕，
        // 用户还会以为软件在乱翻译。有效字符不足两个的直接丢掉。
        if (!BackChecker.isMeaningful(text)) {
            ui.post { b.tvHint.text = "捕到一段杂音（「${text.take(6)}」），已忽略。" }
            return
        }

        // 同一段话被 VAD 切两次：2.5 秒内与上一条高度相似就不重复上屏。
        // 截图里「明天我开会，后天回。」连出两条、两条都标红，就是这个原因。
        val nowMs = System.currentTimeMillis()
        if (text.length >= 3 && lastSrc.isNotEmpty() && nowMs - lastSrcAt < 2500 &&
            BackChecker.similarity(text, lastSrc) >= 0.9f
        ) {
            lastSrcAt = nowMs
            ui.post { b.tvHint.text = "同一句重复段，已合并（不重复翻译）" }
            return
        }
        lastSrc = text
        lastSrcAt = nowMs

        // 安全网：模型判成中文，但识别文本里假名占比很高 —— 几乎肯定是日语。
        // LID 实测 30/30 就对，所以这个分支正常情况下不会触发；
        // 留着是为了万一某个口音/噪声让 LID 判错，用户还能一键改方向。
        if (srcLang == "zh" && kanaRatio(text) >= 0.3f) altJaText = text

        // 短语表优先：命中就用人工对照的标准译文。
        // 一是快（省掉 200~600ms 模型推理），二是避开小模型在孤立短语上的固定错译
        // （ありがとう→苍苍苍、お会計お願いします→请给我账户、可以刷卡吗→カードを塗れますか）
        val hit = phrases?.lookup(srcLang, text)
        var unk = 0
        var out = ""
        var fromPhrase = false
        if (hit != null) {
            out = hit
            fromPhrase = true
        } else if (srcLang == "zh") {
            // 槽位直出（v2.3）：框架 × 术语表名词，拼出来的日文是确定性的，不经过模型。
            // 「我想买个面膜」实测被模型译成「このおっぱい買いたい」，
            // 这类句子语法固定、名词封闭，没必要赌模型。命中即直出。
            val slot = SlotFill.zhToJa(text, terms)
            if (slot != null) {
                out = slot
                fromPhrase = true
            } else {
                val engine = mtZhJa
                val raw = engine?.translate(text) ?: return
                unk = engine.lastUnkCount
                var o = postProcess(srcLang, text, raw)
                o = terms.fixZhToJa(text, o)
                out = o
            }
        } else {
            val engine = mtJaZh
            val raw = engine?.translate(text) ?: return
            unk = engine.lastUnkCount
            var o = postProcess(srcLang, text, raw)
            o = terms.fixJaToZh(text, o)
            out = o
        }

        // ---- 回译校验（v2.0 起）----
        // 译完立刻把译文用反向模型译回源语言，和原句比对打分：
        // 「我想买个面膜」译成「このおっぱい買いたい」时，回译会变成「想买这个胸部」。
        // 这是不需要联网、不需要第二个大模型就能做的自检。
        var back: String? = null
        var score = -1f
        var missingMod = emptyList<String>()
        var missingModZh = emptyList<String>()
        var missingKeys = emptyList<String>()
        var rep = 0f
        if (checkOn && !fromPhrase) {
            val rev = revTranslate(srcLang, out)
            if (!rev.isNullOrBlank()) {
                back = rev
                score = BackChecker.similarity(text, rev)
                // 整句译崩（典型：长句 + 生词）时，拆成子句逐句重译再比一次，
                // 小模型在短句上的准确率明显更高，能救回相当一部分句子。
                if (BackChecker.grade(score) == BackChecker.GRADE_BAD) {
                    val rebuilt = retranslateByClause(srcLang, text)
                    if (rebuilt != null) {
                        val rev2 = revTranslate(srcLang, rebuilt)
                        if (!rev2.isNullOrBlank()) {
                            val s2 = BackChecker.similarity(text, rev2)
                            if (s2 > score + 0.06f) {
                                out = rebuilt
                                back = rev2
                                score = s2
                            }
                        }
                    }
                }
            }
            rep = BackChecker.repetition(out)
            // 关键实词整段没回来（v2.1 新增）：
            // 「面膜」被换成「乳房」时其余词全对上，总分能到 47%，只有逐段查才看得见。
            // 只在中文源句上有意义——日语原文和中文回译之间本来就没有字面可比性。
            // 必须用「最终采用的译文 + 对应的回译」来查：拆句重译成功时 out/back
            // 都已换过一轮，拿旧 rev 去查会把救回来的句子又判成缺词。
            if (srcLang == "zh" && back != null) missingKeys = BackChecker.missingKeys(text, back!!)
            // 必现限定词：二手、新的、免费……这类词漏掉会直接改变意思，模型又最爱吞定语。
            // 括注补回的是日文说法（对方看得到才有用），提示行要写中文。
            missingMod = terms.missingModifiers(text, out)
            missingModZh = terms.missingModifierNames(text, out)
            if (missingMod.isNotEmpty()) out = out + "（" + missingMod.joinToString("、") + "）"
            // v2.1：删掉了「术语命中就把分数抬过线」的加成。
            // 那条逻辑本意是救假红，结果把「面膜→おっぱい」这种错句硬抬成绿勾
            // （术语表里面膜对应フェイスマスク，命中了）。宁可误红，不可假绿。
        }

        val tgtLang = if (srcLang == "zh") "ja" else "zh"
        val cost = System.currentTimeMillis() - t0

        // 缺字提示只上字幕，不进播报：读出来会被 TTS 念成「缺字三」
        val shown = if (unk > 0) "$out  ⟨缺 $unk 字⟩" else out

        // 备选：这一句有可能其实是另一种语言（8 字以内的形态判据不可靠）。
        // 在 worker 上顺手算好，界面上给一个一键纠正，不阻塞主链路。
        var altLang: String? = null
        var altSrc: String? = null
        var altDst: String? = null
        if (srcLang == "zh") {
            val cand = altJaText
            if (!cand.isNullOrEmpty()) {
                val ph = phrases?.lookup("ja", cand)
                val r = ph ?: mtJaZh?.translate(cand)
                if (!r.isNullOrEmpty()) {
                    val o = if (ph != null) ph else run {
                        var x = postProcess("ja", cand, r)
                        terms.fixJaToZh(cand, x)
                    }
                    if (o.trim() != out.trim()) {
                        altLang = "ja"
                        altSrc = cand
                        altDst = o
                    }
                }
            }
        }

        // 判级（v2.1 重写）：所有路径都必须走 gradeOf 这一个出口，
        // 别再在 handleSegment 里内联一套阈值——v2.0 就是因为「实盘一套、自测一套、
        // 回归一套」三套阈值不一致，屏幕上打绿勾、日志里却是错的。
        // gradeOf 传进去的是**未补括注**的模型原译：括注是自己写进去的，
        // 拿「括注里有面膜」去证明「模型译对了」正是 v2.0 翻车的直接原因。
        val bare = out
        val grade = if (fromPhrase) BackChecker.GRADE_OK + 1
        else gradeOf(srcLang, text, bare, back ?: "", score)
        val backShow = back
        val modsShow = missingMod
        val modsZhShow = missingModZh
        val keysShow = missingKeys

        ui.post {
            val views = addSubtitle(srcLang, text, shown, cost)
            markCheck(views, grade, score, backShow, fromPhrase, modsShow, modsZhShow, keysShow)
            if (altLang != null && altSrc != null && altDst != null) {
                offerAlt(views, altLang, altSrc, altDst)
            }
            status("同传中 · 本句 ${cost}ms")
        }

        if (ttsOn) {
            val c = cap
            val v = vad
            c?.muted = true
            // 兜底复位：某些 TTS 引擎在语音包缺失时不回调 onDone，麦克风会被永久静音
            // 恢复时顺便重置断句器，否则播报前那半句会和恢复后的第一句拼成一条残缺字幕
            val unlock = Runnable {
                c?.muted = false
                v?.reset()
            }
            ui.postDelayed(unlock, 12000)
            tts.speak(out, tgtLang) {
                ui.removeCallbacks(unlock)
                c?.muted = false
                v?.reset()
            }
        }
    }

    /**
     * 折叠识别结果里的相邻重复片段（复述压缩）。
     *
     * 只折叠长度 ≥2 的片段：「开两开两天会」→「开两天会」、「明天明天我会去」→「明天我会去」。
     * 单字重复（看看、说说、慢慢、常常）在中文里本来就是正常说法，一概不动。
     * 反复扫描到稳定为止，处理「开两开两开两天」这种连叠。
     */
    private fun collapseRepeat(s: String): String {
        if (s.length < 4) return s
        var t = s
        var pass = 0
        while (pass++ < 6) {
            var changed = false
            val sb = StringBuilder(t.length)
            var i = 0
            while (i < t.length) {
                var folded = false
                var len = minOf(6, (t.length - i) / 2)
                while (len >= 2) {
                    val a = t.substring(i, i + len)
                    val b = t.substring(i + len, minOf(t.length, i + 2 * len))
                    if (b.length == len && b == a) {
                        sb.append(a)
                        i += 2 * len
                        folded = true
                        changed = true
                        break
                    }
                    len--
                }
                if (!folded) {
                    sb.append(t[i])
                    i++
                }
            }
            t = sb.toString()
            if (!changed) break
        }
        return t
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

    /** 反向翻译：中文句用日→中模型，日语句用中→日模型。用于回译校验。 */
    private fun revTranslate(srcLang: String, text: String): String? {
        val e = if (srcLang == "zh") mtJaZh else mtZhJa
        val r = e?.translate(text)
        return if (r.isNullOrBlank()) null else squeezeCjkSpaces(r.trim())
    }

    /**
     * 按标点拆句重译。只在回译分数极低（整句译崩）时调用。
     * 短句是小模型的主场：实测短句 CER 个位数，长句会掉到 20% 以上，
     * 所以「拆开 + 逐句译 + 拼回去」经常比一次译整句准。
     */
    private fun retranslateByClause(srcLang: String, text: String): String? {
        val parts = BackChecker.splitClauses(text)
        if (parts.size < 2) return null
        val sb = StringBuilder()
        for (p in parts) {
            val ph = phrases?.lookup(srcLang, p)
            val one = ph ?: run {
                val e = if (srcLang == "zh") mtZhJa else mtJaZh
                e?.translate(p)
            }
            if (one.isNullOrBlank()) continue
            val x = if (ph != null) {
                one
            } else {
                var y = postProcess(srcLang, p, one)
                y = if (srcLang == "ja") terms.fixJaToZh(p, y) else terms.fixZhToJa(p, y)
                y
            }
            sb.append(x)
        }
        val r = sb.toString().trim()
        return if (r.isEmpty()) null else r
    }

    /**
     * 字幕底部的校验行。三档：
     *   ✓ 回译核对通过 —— 反向译回来和原句高度一致，基本可以照着说
     *   ⚠ 存疑       —— 有实词没回来，可能漏译或换了说法，听的时候留个心
     *   ✗ 疑似错译   —— 回译和原句基本不是一回事，译文会同时变红
     * 分数和回译原文都写出来，让人自己判断，而不是替用户决定「这句不许看」。
     */
    private fun markCheck(
        views: Array<View>,
        grade: Int,
        score: Float,
        back: String?,
        fromPhrase: Boolean,
        mods: List<String>,
        modsZh: List<String>,
        keys: List<String>,
    ) {
        val card = views[0] as LinearLayout
        val trans = views[2] as TextView
        val dp = resources.displayMetrics.density
        val tv = TextView(this).apply {
            textSize = 11.5f
            setPadding(0, (5 * dp).toInt(), 0, 0)
            setLineSpacing((2 * dp), 1f)
        }
        val pct = if (score < 0f) 0 else (score * 100).toInt()
        when {
            fromPhrase -> {
                tv.text = "✓ 常用语直出（人工对照，未经模型）"
                tv.setTextColor(ContextCompat.getColor(this@MainActivity, R.color.ok))
            }
            grade < 0 -> {
                tv.text = "· 未校验（校验开关关闭，或回译失败）"
                tv.setTextColor(ContextCompat.getColor(this@MainActivity, R.color.text_dim))
            }
            grade == BackChecker.GRADE_OK -> {
                // 通过的句子也把回译摆出来：不做二次改写的模型，唯一可靠的核对方式
                // 就是让人自己扫一眼回译，绿字只是"没发现明显问题"，不是"绝对正确"
                tv.text = if (back.isNullOrEmpty()) {
                    "✓ 回译核对通过 $pct%"
                } else {
                    "✓ 回译核对通过 $pct% · 回「$back」"
                }
                tv.setTextColor(ContextCompat.getColor(this@MainActivity, R.color.ok))
            }
            grade == BackChecker.GRADE_WARN -> {
                tv.text = "⚠ 存疑 $pct% · 回译「${back ?: ""}」"
                tv.setTextColor(ContextCompat.getColor(this@MainActivity, R.color.warn))
                trans.setTextColor(ContextCompat.getColor(this@MainActivity, R.color.warn))
            }
            else -> {
                tv.text = "✗ 疑似错译 $pct% · 回译「${back ?: ""}」"
                tv.setTextColor(ContextCompat.getColor(this@MainActivity, R.color.bad))
                trans.setTextColor(ContextCompat.getColor(this@MainActivity, R.color.bad))
            }
        }
        // 附加信息一律用中文说，别把日语词丢给看不懂日语的用户
        // （v2.0 这里直接打印了「フェイスマスク」，等于没说）
        val keysExtra = keys.filter { k -> modsZh.none { it == k || it.contains(k) || k.contains(it) } }
        if (modsZh.isNotEmpty()) {
            tv.append(" · 限定词漏译：" + modsZh.joinToString("、") +
                    "（已括注 " + mods.joinToString("、") + "，对方听得到、但模型原译是错的）")
        }
        if (keysExtra.isNotEmpty()) {
            tv.append(" · 关键实词没译出：" + keysExtra.joinToString("、"))
        }
        card.addView(tv)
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
                val zhR = asr?.transcribeEx(zhAudio)
                val zhText = zhR?.text?.let { squeezeCjkSpaces(it.trim()) }
                val zhLang = zhR?.lang ?: ""
                val t1 = System.currentTimeMillis()
                val zhToJa0 = zhText?.let { mtZhJa?.translate(it) }
                val unkZh = mtZhJa?.lastUnkCount ?: 0
                val zhToJa = if (zhText != null && zhToJa0 != null) {
                    terms.fixZhToJa(zhText, zhToJa0)
                } else {
                    zhToJa0
                }
                val t2 = System.currentTimeMillis()

                val jaR = asr?.transcribeEx(jaAudio)
                val jaText = jaR?.text?.let { squeezeCjkSpaces(it.trim()) }
                val jaLang = jaR?.lang ?: ""
                val t3 = System.currentTimeMillis()
                val jaToZh0 = jaText?.let { mtJaZh?.translate(it) }
                val unkJa = mtJaZh?.lastUnkCount ?: 0
                val jaToZh = if (jaText != null && jaToZh0 != null) {
                    terms.fixJaToZh(jaText, postProcess("ja", jaText, jaToZh0))
                } else {
                    jaToZh0
                }
                val t4 = System.currentTimeMillis()

                // 自测里也把回译校验跑一遍：界面上这两条字幕要能看到校验结论，
                // 否则用户自测完全看不出"校验到底有没有在工作"
                val backZhJa = zhToJa?.let { mtJaZh?.translate(it) }
                val backJaZh = jaToZh?.let { mtZhJa?.translate(it) }
                val scoreZhJa =
                    if (zhText != null && backZhJa != null) BackChecker.similarity(zhText, backZhJa) else -1f
                val scoreJaZh =
                    if (jaText != null && backJaZh != null) BackChecker.similarity(jaText, backJaZh) else -1f
                val t5 = System.currentTimeMillis()

                // 术语表自检：先看加载了多少条，再用两句构造样例验证「漏译才补注」的判定
                println("TermGuard 术语表 ${terms.size} 条")
                println("TermGuard A: " + terms.fixJaToZh("トヨタ自動車の治験を開始します", "开始临床试验"))
                println("TermGuard B: " + terms.fixJaToZh("厚生労働省の承認申請", "提交申请"))

                // 已知翻车句演示（v2.1）：直接把用户实测截图里那句放上来，
                // 让自测就能看到判定是不是把错译抓住了，而不是只信日志
                val crashSrc = "我想买个面膜，这块多少钱?"
                val crashRaw = mtZhJa?.translate(crashSrc)
                val crashBare = if (crashRaw != null) postProcess("zh", crashSrc, crashRaw) else ""
                val crashBack = if (crashBare.isEmpty()) "" else (revTranslate("zh", crashBare) ?: "")
                val crashScore = if (crashBack.isEmpty()) -1f else BackChecker.similarity(crashSrc, crashBack)
                val crashMod = terms.missingModifiers(crashSrc, crashBare)
                val crashModZh = terms.missingModifierNames(crashSrc, crashBare)
                val crashShown = if (crashMod.isEmpty()) crashBare
                else crashBare + "（" + crashMod.joinToString("、") + "）"
                val crashGrade = if (crashScore < 0f) -1
                else gradeOf("zh", crashSrc, crashBare, crashBack, crashScore)
                val crashKeys = if (crashBack.isEmpty()) emptyList()
                else BackChecker.missingKeys(crashSrc, crashBack)
                println("[已知翻车句] $crashSrc → $crashBare / 回「$crashBack」/${(crashScore * 100).toInt()}% " +
                        "等级=${crashGrade} 关键实词缺失=${crashKeys.joinToString("/")}")

                // 槽位直出演示（v2.3）：这几句是「框架 × 术语表名词」，应全部命中，
                // 且日文必须无「おっぱい」这类模型错词
                for (probe in listOf(
                    "我想买个面膜", "这个防晒霜多少钱", "有充电宝吗",
                    "洗手间在哪里", "去东京站怎么走", "可以刷卡吗", "来一杯热咖啡"
                )) {
                    val out = SlotFill.zhToJa(probe, terms)
                    println("[槽位直出] $probe → ${out ?: "未命中(走模型)"}")
                }

                // 复述压缩 + 短语表演示（v2.2）：截图里这几句是错误最集中的地方，
                // 压缩后能不能命中人工对照表，是"降错误率"最直接的证据
                for (probe in listOf(
                    "明天我会开两开两天会，后天回。",
                    "明天明天我会去开个会，晚两天回。",
                    "明天我开会，后天回。"
                )) {
                    val fixed = collapseRepeat(probe)
                    val ph = phrases?.lookup("zh", fixed)
                    println("[复述压缩] $probe → $fixed / 短语表=${ph ?: "未命中(走模型)"}")
                }

                ui.post {
                    val vZh = addSubtitle("zh", zhText ?: "(中文识别失败)", zhToJa ?: "(翻译失败)", 0)
                    markCheck(
                        vZh,
                        if (scoreZhJa < 0f) -1
                        else gradeOf("zh", zhText ?: "", zhToJa0 ?: "", backZhJa ?: "", scoreZhJa),
                        scoreZhJa, backZhJa, false, emptyList(), emptyList(), emptyList()
                    )
                    val vJa = addSubtitle("ja", jaText ?: "(日语识别失败)", jaToZh ?: "(翻译失败)", 0)
                    markCheck(
                        vJa,
                        if (scoreJaZh < 0f) -1
                        else gradeOf("ja", jaText ?: "", jaToZh ?: "", backJaZh ?: "", scoreJaZh),
                        scoreJaZh, backJaZh, false, emptyList(), emptyList(), emptyList()
                    )
                    // 已知翻车句：这一条必须看到红字（或至少黄字）+ 括注，看到绿勾就是没修好
                    val vCrash = addSubtitle("zh", crashSrc, crashShown, 0)
                    markCheck(vCrash, crashGrade, crashScore, crashBack, false, crashMod, crashModZh, crashKeys)
                    val msg = "中识别 ${t1 - t0}ms · 中译日 ${t2 - t1}ms | 日识别 ${t3 - t2}ms · 日译中 ${t4 - t3}ms" +
                            "\n回译校验 ${t5 - t4}ms · 术语表 ${terms.size} 条 · 常用语 ${phrases?.size ?: 0} 条" +
                            "\nunk：中译日 $unkZh ／ 日译中 $unkJa · LID：中文语音判 $zhLang ／ 日文语音判 $jaLang"
                    b.tvHint.text = msg + "\nTTS：中文" +
                            (if (tts.zhOk) "可用" else "缺失") + "／日语" +
                            (if (tts.jaOk) "可用" else "缺失")
                    status("自测完成")
                    // 真播一句，验证 TTS 引擎确实能出声（听不到也没关系，看日志）
                    jaToZh?.let { tts.speak(it, "zh") {} }
                }

                // 真人录音回归：合成音通过不代表真实说话准，必须单独量一遍
                realRegression()
                shortLidTest()
                textRegression()
                // 用一条短日文真实走一遍 handleSegment，确认「这句其实是日语」按钮
                // 真的能出现在界面上（不是只在日志里判定对了）
                val demo = readWavAsset("short/ja_02.wav")
                if (demo.isNotEmpty()) handleSegment(demo)
                // 再走一条真人中文录音：不进短语表，走「识别→模型翻译→回译校验」完整链路，
                // 这样自测截图里就能看到校验行在真实路径上是什么样
                val demoZh = readWavAsset("real/zh_00.wav")
                if (demoZh.isNotEmpty()) {
                    val cut = if (demoZh.size > 96000) demoZh.copyOfRange(0, 96000) else demoZh
                    handleSegment(cut)
                }
            } catch (e: Exception) {
                ui.post {
                    b.tvHint.text = "自测异常：" + (e.message ?: e.javaClass.simpleName)
                    status("自测异常")
                }
            }
        }
    }

    /**
     * 判级（实盘、自测、文本回归共用这一处，避免三套逻辑各不相同）。
     *
     * 三道独立检查，任何一道不过就不许给绿勾：
     *   1) 关键实词段整段没回来 → 至少存疑；命中必现限定词或不止一段丢失 → 直接错译
     *   2) 必现限定词漏译 → 最高存疑（确证的漏译，不是猜测）
     *   3) 译文自己在复述打转 → 最高存疑
     */
    private fun gradeOf(srcLang: String, src: String, out: String, back: String, score: Float): Int {
        if (score < 0f) return -1
        var g = BackChecker.grade(score)
        val keys = if (srcLang == "zh" && back.isNotEmpty()) BackChecker.missingKeys(src, back) else emptyList()
        val modsZh = terms.missingModifierNames(src, out)
        if (keys.isNotEmpty()) {
            val critMiss = keys.any { k -> modsZh.any { it == k || it.contains(k) || k.contains(it) } }
            // 分档说明（这是 v2.1 的判级核心，改之前先读这段）：
            //  · 命中的是必现限定词（面膜/二手/打折…）→ 直接红。这类词丢掉就是信息丢了，
            //    回译模型不会无缘无故把它换个说法。
            //  · 普通实词段丢失 + 分数已经很低（<0.42）→ 红。
            //  · 普通实词段丢失 + 分数还行，或一口气丢了 3 段以上 → 黄。
            //    长句里回译模型自己会改写（「最宽的河流」→「最大的河流」，
            //    「河段」→「部分」），把正译判红会让人不再信这个校验。
            //  · 结构检查只能加重、不能减轻：两瓶水那句回译只有 28%，
            //    本来该红，若这里直接赋值会把红色拉回黄色，等于又给错句放行。
            val struct = when {
                critMiss -> BackChecker.GRADE_BAD
                score < 0.42f || keys.size >= 3 -> BackChecker.GRADE_BAD
                else -> BackChecker.GRADE_WARN
            }
            if (struct < g) g = struct
        }
        if (modsZh.isNotEmpty() && g == BackChecker.GRADE_OK) g = BackChecker.GRADE_WARN
        if (BackChecker.repetition(out) >= 0.30f && g == BackChecker.GRADE_OK) g = BackChecker.GRADE_WARN
        return g
    }

    /**
     * 文本级回归：不经语音，直接把句子喂给翻译+回译校验，量三件事——
     * 译文对不对、回译分是多少、低分时有没有被分句重译救回来。
     *
     * 用真实场景句（购物 / 交通 / 日常），因为这些正是小模型最容易翻车的地方：
     * 「我想买个面膜」→「このおっぱい買いたい」、「最近的二手电器店」→ 丢掉「二手」。
     * 结果打到 logcat（tag: System.out），配合 adb logcat 看。
     */
    private fun textRegression() {
        val zhCases = listOf(
            "最近的二手电器店在哪里?",
            "我有一个10岁的儿子，他很喜欢玩玩具枪。",
            "我想买个面膜，这块多少钱?",
            "这个可以打折吗?",
            "去新宿站怎么走?",
            "这附近有便利店吗?",
            "这个可以免税吗?",
            "我想退货，可以吗?",
            "太贵了，能便宜一点吗?",
            "我要买两瓶水。",
        )
        val jaCases = listOf(
            "すみません、トイレはどこですか。",
            "これはいくらですか。",
            "カードで払えますか。",
            "新宿駅までどう行けばいいですか。",
            "おすすめは何ですか。",
            "これをください。",
            "試着してもいいですか。",
            "現金しか使えませんか。",
        )
        println("[回译回归] 术语表 ${terms.size} 条 / 必现限定词 ${terms.critSize} 条 / 常用语 ${phrases?.size ?: 0} 条")

        // bare = 模型自己的译文（不含我们补的括注）；shown = 界面上要显示的（可能带括注）。
        // 判级必须拿 bare：括注是我们写进去的，用它去证明「译对了」正是 v2.0 的翻车点。
        data class R(val bare: String, val shown: String, val back: String, val score: Float)

        fun translateOnce(srcLang: String, s: String): R {
            val ph = phrases?.lookup(srcLang, s)
            if (ph != null) return R(ph, ph, "（常用语，未校验）", 1f)
            val e = if (srcLang == "zh") mtZhJa else mtJaZh
            val raw = e?.translate(s) ?: return R("(翻译失败)", "(翻译失败)", "", -1f)
            var out = postProcess(srcLang, s, raw)
            out = if (srcLang == "ja") terms.fixJaToZh(s, out) else terms.fixZhToJa(s, out)
            val bare = out

            // 限定词补注抽成局部函数：分句重译后也要重新补一遍，
            // 否则「面膜」这种词在重译结果里同样会消失
            fun addMods(text: String): String {
                if (srcLang != "zh") return text
                val miss = terms.missingModifiers(s, text)
                return if (miss.isEmpty()) text else text + "（" + miss.joinToString("、") + "）"
            }
            val shown = addMods(bare)

            val back = revTranslate(srcLang, bare) ?: ""
            var score = if (back.isEmpty()) -1f else BackChecker.similarity(s, back)
            // 分句重译尝试（仅中译日侧容易整句崩，日译中侧短句本来就稳）
            if (score >= 0f && BackChecker.grade(score) == BackChecker.GRADE_BAD) {
                val rebuilt = retranslateByClause(srcLang, s)
                if (rebuilt != null) {
                    val b2 = revTranslate(srcLang, rebuilt)
                    if (!b2.isNullOrBlank()) {
                        val s2 = BackChecker.similarity(s, b2)
                        if (s2 > score + 0.06f) {
                            println("    ↳ 分句重译生效：$rebuilt  (${(s2 * 100).toInt()}%)")
                            return R(rebuilt, addMods(rebuilt), b2, s2)
                        }
                    }
                }
            }
            return R(bare, shown, back, score)
        }

        var ok = 0
        var warn = 0
        var badCount = 0
        for ((dir, cases) in listOf("zh" to zhCases, "ja" to jaCases)) {
            println("[回译回归] ===== " + (if (dir == "zh") "中译日" else "日译中") + " =====")
            for (s in cases) {
                val r = translateOnce(dir, s)
                val g = gradeOf(dir, s, r.bare, r.back, r.score)
                when (g) {
                    BackChecker.GRADE_OK -> ok++
                    BackChecker.GRADE_WARN -> warn++
                    BackChecker.GRADE_BAD -> badCount++
                }
                val keys = if (dir == "zh" && r.back.isNotEmpty()) BackChecker.missingKeys(s, r.back) else emptyList()
                println("[回译回归] 原: $s")
                println("    译: ${r.shown}")
                println("    回: ${r.back}")
                println("    分: ${if (r.score < 0f) "n/a" else (r.score * 100).toInt().toString() + "%"}  等级: " +
                        when (g) {
                            BackChecker.GRADE_OK -> "通过"
                            BackChecker.GRADE_WARN -> "存疑"
                            BackChecker.GRADE_BAD -> "疑似错译"
                            else -> "未校验"
                        } +
                        (if (keys.isEmpty()) "" else "  关键实词缺失: " + keys.joinToString("/")) +
                        "  重复度: " + String.format("%.2f", BackChecker.repetition(r.bare)))
            }
        }
        println("[回译回归] 汇总：通过 $ok / 存疑 $warn / 疑似错译 $badCount")
    }

    /**
     * 真人录音回归：用 assets/test/real 里的 FLEURS 真人语音（不是 TTS 合成音）
     * 跑「真实 VAD 参数断句 → 识别」，结果打到 logcat，和参考文本并排看。
     *
     * 为什么要单独跑：同一套引擎，合成音的 CER 只有 2.9%，真人录音是 20.9%
     * （Vosk 时期数据），差 7 倍。只用合成音自测会严重高估准确度，
     * 所以这里固定放几条真人样本做守门。
     */
    private fun realRegression() {
        val dir = "real"
        val files = runCatching {
            assets.list("test/$dir")?.filter { it.endsWith(".wav") } ?: emptyList()
        }.getOrDefault(emptyList()).sorted()
        if (files.isEmpty()) {
            println("[真人回归] assets/test/$dir 下没有 wav，跳过")
            return
        }
        val truth = HashMap<String, String>()
        runCatching {
            assets.open("test/$dir/truth.tsv").bufferedReader().forEachLine { line ->
                val p = line.split('\t')
                if (p.size >= 2) truth[p[0]] = p[1]
            }
        }
        println("[真人回归] 共 ${files.size} 条真人录音")
        for (f in files) {
            val audio = readWavAsset("$dir/$f")
            if (audio.isEmpty()) {
                println("[真人回归] $f 读取失败")
                continue
            }
            // 用和实盘完全一致的 VAD 参数断句
            val vad = VadSegmenter()
            val segs = ArrayList<FloatArray>()
            var off = 0
            while (off < audio.size) {
                val n = minOf(1600, audio.size - off)   // 100ms 一块，模拟实时喂入
                val slice = FloatArray(n)
                System.arraycopy(audio, off, slice, 0, n)
                vad.push(slice)?.let { segs.add(it) }
                off += n
            }
            vad.flush()?.let { segs.add(it) }

            val key = f.removeSuffix(".wav")
            val sb = StringBuilder()
            // 断句器一段都没切出来时（整段录音音量低于门限），整段直接送识别，
            // 否则回归只测出「VAD 挡住了」，测不到识别引擎在这句话上的真实水平。
            val useSegs: List<FloatArray> = if (segs.isEmpty()) listOf(audio) else segs
            if (segs.isEmpty()) println("[真人回归] $key 断句器未切出段，改为整段送识别")
            for (seg in useSegs) {
                // 单模型下识别文本本身就是原文，不用再挑「哪个模型的结果更像」
                val rr = asr?.transcribeEx(seg)
                sb.append(rr?.text?.trim().orEmpty())
            }
            val hyp = squeezeCjkSpaces(sb.toString()).trim()
            val ref = truth[key] ?: ""
            println("[真人回归] $key  段数=${segs.size}  时长=${audio.size / 16000f}s")
            println("    参考: $ref")
            println("    识别: $hyp")
        }
        println("[真人回归] 完成")
    }

    /**
     * 短句纠正回归：验证「8 字以内的日文句会被判成中文，但必须能给出纠正候选」。
     * 样本是 TTS 合成的中日日常短句（いくらですか / ありがとう / 洗手间在哪 / 多少钱）。
     */
    private fun shortLidTest() {
        val files = runCatching {
            assets.list("test/short")?.filter { it.endsWith(".wav") } ?: emptyList()
        }.getOrDefault(emptyList()).sorted()
        if (files.isEmpty()) {
            println("[短句纠正] 没有样本，跳过")
            return
        }
        val truth = HashMap<String, String>()
        runCatching {
            assets.open("test/short/truth.tsv").bufferedReader().forEachLine { line ->
                val p = line.split('\t')
                if (p.size >= 2) truth[p[0]] = p[1].trim()
            }
        }
        println("[短句 LID] 共 ${files.size} 条")
        var ok = 0
        for (f in files) {
            val audio = readWavAsset("short/$f")
            if (audio.isEmpty()) continue
            val rr = asr?.transcribeEx(audio)
            val t = rr?.text?.trim().orEmpty()
            val mlang = rr?.lang ?: ""
            val lang = when {
                mlang.contains("ja") -> "ja"
                mlang.contains("zh") -> "zh"
                looksJapanese(t) -> "ja"
                else -> "zh"
            }
            var alt: String? = null
            if (lang == "zh" && kanaRatio(t) >= 0.3f) alt = t
            val want = truth[f.removeSuffix(".wav")] ?: "?"
            if (lang == want) ok++
            println("[短句 LID] $f 实际=$want 判定=$lang 模型标签=$mlang 纠正按钮=${alt != null}")
            println("    识别=[$t]")
            if (alt != null) {
                val ph = phrases?.lookup("ja", alt)
                val d = ph ?: mtJaZh?.translate(alt)
                println("    纠正后日译中=[${d ?: ""}]${if (ph != null) "（短语表命中）" else ""}")
            }
        }
        println("[短句 LID] 正确 $ok/${files.size}")

        println("[短语表] 共 ${phrases?.size ?: 0} 条")
        for (t in listOf("ありがとう", "トイレはどこ", "お会計お願いします", "いくら", "多少钱", "可以刷卡吗", "太贵")) {
            val isJa = t.any { it.code in 0x3040..0x30ff }
            val d = if (isJa) "ja" else "zh"
            println("    查表[$d] $t → ${phrases?.lookup(d, t) ?: "(未命中)"}")
        }
    }

    /** 读 assets/test 下的 16k 单声道 WAV，转成 -1..1 的 float。 */    private fun readWavAsset(name: String): FloatArray {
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

    /**
     * 判断一段识别结果「像不像日文」：字数≥8 且假名占比≥0.45。
     *
     * 门槛来自 60 条 FLEURS 真人录音实测（100% 判对，见 handleSegment 里的说明）：
     * 中文语音送日文模型只出 2~19 字（中位 2），日文语音送日文模型出 22~81 字（中位 41）。
     * 8 字门槛留在两者中间，且假名比 0.45 也避开中文误输出「千葉にある…」那条（假名比 0.42）。
     */
    private fun looksJapanese(text: String): Boolean {
        if (text.isBlank()) return false
        var kana = 0
        var total = 0
        for (c in text) {
            if (c.isWhitespace()) continue
            total++
            if (c in '\u3040'..'\u30ff') kana++
        }
        return total >= 8 && kana.toFloat() / total >= 0.45f
    }

    /** 假名（平假名 \u3040-\u309F + 片假名 \u30A0-\u30FF）占非空白字符的比例。 */
    private fun kanaRatio(text: String): Float {
        var kana = 0
        var total = 0
        for (c in text) {
            if (c.isWhitespace()) continue
            total++
            if (c in '\u3040'..'\u30ff') kana++
        }
        return if (total == 0) 0f else kana.toFloat() / total
    }

    // ---------------- 界面 ----------------

    private fun addSubtitle(srcLang: String, src: String, dst: String, cost: Long): Array<View> {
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
        return arrayOf(card, tag, trans)
    }

    /**
     * 「这句其实是日语／中文？」一键纠正。
     * 8 字以内的日文句靠输出形态判不出来（实测上限 87%，而且错的方向是把中文音译成片假名），
     * 所以不赌阈值，把决定权交给用户：点一下就把这条字幕换成另一种语言的版本，
     * 并且接下来 60 秒按该语言处理，避免每句都要点。
     */
    private fun offerAlt(views: Array<View>, altLang: String, altSrc: String, altDst: String) {
        val card = views[0] as LinearLayout
        val tag = views[1] as TextView
        val trans = views[2] as TextView
        val dp = resources.displayMetrics.density
        val name = if (altLang == "ja") "日语" else "中文"
        val btn = TextView(this).apply {
            text = "这句其实是${name}？点这里改"
            textSize = 12f
            setTextColor(ContextCompat.getColor(this@MainActivity, R.color.accent))
            setPadding(0, (8 * dp).toInt(), 0, 0)
            isClickable = true
        }
        btn.setOnClickListener {
            tag.text = "【${if (altLang == "ja") "日" else "中"}】$altSrc"
            trans.text = altDst
            lockLang = altLang
            lockUntil = System.currentTimeMillis() + 60_000
            btn.text = "已按${name}处理（60 秒内短句沿用）"
            btn.isEnabled = false
        }
        card.addView(btn)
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
        asr?.close()
        mtZhJa?.close()
        mtJaZh?.close()
        worker.shutdownNow()
    }
}
