package com.jazh.interpreter

/**
 * 回译校验（back-translation check）。
 *
 * 为什么需要它：opus-mt 是 77M 参数的袖珍模型，没有上下文、没有提示词，
 * 它会把「面膜」译成「おっぱい」、把「10 岁的儿子」的主语吞掉、把「二手」这种
 * 定语整词丢掉，而单看译文（尤其是不懂日语的人看）完全发现不了。译错一句
 * 「这块多少钱」还能靠情境蒙过去，译错一句「我想买个面膜」就会当场翻车。
 *
 * 做法：译完立刻用反向模型把译文再译回源语言，和原句比对。
 *
 * 度量为什么不是简单的全句相似度：实测发现字符 bigram 的 F1 排序是乱的——
 *   「这个可以免税吗」→「这是免税吗」F1 只有 0.40（译文其实完全正确）
 *   「我想买个面膜」→「想买这个胸部」F1 反而有 0.47（译文是灾难性错误）
 * 因为回译会把虚词、语序、句式全换掉，字面差异淹没了真正的语义差异。
 *
 * 所以主判据换成「内容词命中率」：只取汉字组成的内容 bigram（中文排除「的了
 * 吗是在这个」这类虚词字，日语只取汉字——假名基本是助词和词尾，片假名在回译
 * 里常被改写成英文或汉字），看原文的内容词有多少回到了回译里。
 *   「面膜」在「想买这个胸部」里一个都没有 → 命中 0，抓得住
 *   「免税」在「这是免税吗」里完整回来 → 命中 1，不误报
 * 全句 F1 保留 30% 权重做兜底，数字不一致再额外惩罚。
 *
 * 结果只作为「可能错了」的提示，不自动改写译文：改写只会引入新的不确定。
 * 界面按三档标注（通过 / 存疑 / 疑似错译）并附上回译原文，让人自己判断。
 */
object BackChecker {

    /** 通过：可以放心看 */
    const val GRADE_OK = 2
    /** 存疑：有内容没回来，可能漏译修饰语或换了说法 */
    const val GRADE_WARN = 1
    /** 疑似错译：核心内容基本没回来 */
    const val GRADE_BAD = 0

    /**
     * 通过线。
     *
     * v2.0 定在 0.45，实机就出事了：「我想买个面膜」译成「このおっぱい買いたい」，
     * 回译「我想买你的乳房多少钱」明明写着，分数却是 47%，被打了绿勾。
     * 复盘发现 0.45~0.50 正是「句子结构还对、关键词被换掉」的分区——错得最狠的句子
     * 恰好落在这里。所以 v2.1 把线抬到 0.55：宁可多标黄，也不能给错句盖绿章。
     * 正确译文里分数偏低的（换说法多）会落到「存疑」，这是可接受的代价——
     * 黄字的意思是「看一眼」，不是「错了」。
     */
    const val PASS_LINE = 0.55f
    /** 存疑线：低于它就标红。 */
    const val BAD_LINE = 0.35f

    private const val TH_OK = PASS_LINE
    private const val TH_BAD = BAD_LINE

    /** 中文虚词/代词/量词字：出现在内容词里也不代表语义，排除后内容词才干净。 */
    private const val ZH_STOP =
        "的了着过吗呢吧啊呀哦嘛是在有和与就都也很这那个我你他她它们一不没会要想要去来到把被让给说请问" +
            "什么怎哪谁时候可以能还又再只才而且但因为所以如果些点上下里外处"

    /** 日语里语义被虚化、在回译中经常不回来的汉字。 */
    private const val JA_STOP = "何事物时前後中方"

    /** 归一化：全角转半角、转小写、去掉空格与标点，只留字母数字与汉字假名。 */
    fun norm(s: String): String {
        val sb = StringBuilder(s.length)
        for (ch in s) {
            var c = ch
            when {
                ch in 'Ａ'..'Ｚ' -> c = (ch.code - 0xFEE0).toChar()
                ch in 'ａ'..'ｚ' || ch in '０'..'９' -> c = (ch.code - 0xFEE0).toChar()
            }
            if (c.isLetterOrDigit()) sb.append(c.lowercaseChar())
        }
        return sb.toString()
    }

    private fun grams(s: String): List<String> {
        if (s.length <= 2) return s.map { it.toString() }
        val out = ArrayList<String>(s.length)
        for (i in 0 until s.length - 1) out.add(s.substring(i, i + 2))
        return out
    }

    private fun isHiragana(c: Char): Boolean = c.code in 0x3041..0x309F

    private fun isKanji(c: Char): Boolean =
        c.code in 0x4E00..0x9FFF || c.code in 0x3400..0x4DBF

    private fun looksJapanese(s: String): Boolean {
        for (c in s) if (isHiragana(c) || c.code in 0x30A0..0x30FF) return true
        return false
    }

    /**
     * 内容 bigram：两个字符都算「实义字」才算数。
     * 中文：汉字且不在虚词表；日语：只认汉字（假名不算）。
     */
    private fun contentGrams(s: String, ja: Boolean): List<String> {
        if (s.length < 2) return emptyList()
        val out = ArrayList<String>(s.length)
        for (i in 0 until s.length - 1) {
            val a = s[i]
            val b = s[i + 1]
            val ok = if (ja) {
                isKanji(a) && isKanji(b) && JA_STOP.indexOf(a) < 0 && JA_STOP.indexOf(b) < 0
            } else {
                isKanji(a) && isKanji(b) && ZH_STOP.indexOf(a) < 0 && ZH_STOP.indexOf(b) < 0
            }
            if (ok) out.add(s.substring(i, i + 2))
        }
        return out
    }

    private fun multiHit(target: List<String>, pool: List<String>): Int {
        val bag = HashMap<String, Int>(pool.size * 2)
        for (g in pool) bag[g] = (bag[g] ?: 0) + 1
        var hit = 0
        for (g in target) {
            val n = bag[g] ?: 0
            if (n > 0) {
                hit++
                bag[g] = n - 1
            }
        }
        return hit
    }

    private fun f1(ga: List<String>, gb: List<String>): Float {
        if (ga.isEmpty() || gb.isEmpty()) return 0f
        val hit = multiHit(ga, gb)
        if (hit == 0) return 0f
        val precision = hit.toFloat() / gb.size
        val recall = hit.toFloat() / ga.size
        return 2 * precision * recall / (precision + recall)
    }

    /**
     * 原句与回译的相似度，返回 0..1。
     *
     * 主判据是内容词命中率（原文的实义 bigram 有多少回到了回译中），
     * 全句 bigram F1 只占 30% 权重做兜底：
     * 回译句子换说法时，实词基本会回来，虚词常常全变。
     */
    fun similarity(orig: String, back: String): Float {
        val a = norm(orig)
        val b = norm(back)
        if (a.isEmpty() || b.isEmpty()) return 0f
        if (a == b) return 1f

        val ja = looksJapanese(a)
        val ca = contentGrams(a, ja)
        val cb = contentGrams(b, ja)
        val whole = f1(grams(a), grams(b))

        // 实义词太少（纯口语短句，如「おすすめは何ですか」）时内容判据不成立：
        // 这种句子回译必然大变样子，硬判会大面积误报，所以整体抬高。
        val score = if (ca.size < 2) {
            0.5f + 0.5f * whole
        } else {
            val keyHit = if (cb.isEmpty()) 0f else multiHit(ca, cb).toFloat() / ca.size
            0.7f * keyHit + 0.3f * whole
        }

        var s = score

        // 数字不一致是很硬的错误信号：10 歳 ↔ 7 歳、3 个 ↔ 5 个
        val na = digits(a)
        val nb = digits(b)
        if (na.isNotEmpty() && nb.isNotEmpty() && na != nb) s *= 0.55f

        // 长度严重失衡（回译只剩一半）也要压一压
        val ratio = minOf(a.length, b.length).toFloat() / maxOf(a.length, b.length)
        if (ratio < 0.6f) s *= 0.85f

        return s.coerceIn(0f, 1f)
    }

    private fun digits(s: String): List<String> {
        val out = ArrayList<String>(2)
        val sb = StringBuilder()
        for (c in s) {
            if (c in '0'..'9') {
                sb.append(c)
            } else if (sb.isNotEmpty()) {
                out.add(sb.toString())
                sb.setLength(0)
            }
        }
        if (sb.isNotEmpty()) out.add(sb.toString())
        return out
    }

    /**
     * 中文原文的实义段：去掉虚词字之后连续的汉字串（长度 ≥2）。
     * 「我想买个面膜，这块多少钱」→ [面膜, 多少钱]
     *
     * 为什么要切段而不是只看 bigram 命中率：单字虚词一挡，「面膜」这种两字词
     * 就变成一个孤立段；整段在回译里消失，比 bigram 掉几个点严重得多。
     */
    fun keySegmentsZh(text: String): List<String> {
        val n = norm(text).replace(" ", "")
        val out = ArrayList<String>(4)
        val sb = StringBuilder()
        for (c in n) {
            val solid = isKanji(c) && ZH_STOP.indexOf(c) < 0
            if (solid) {
                sb.append(c)
            } else {
                if (sb.length >= 2) out.add(sb.toString())
                sb.setLength(0)
            }
        }
        if (sb.length >= 2) out.add(sb.toString())
        return out.distinct()
    }

    /**
     * 原文里整段没有回到回译中的实义段。
     *
     * 这是总分判据的盲区，也是 v2.0 放走面膜句的直接原因：
     * 「面膜」被译成完全无关的词时，其余词（我想买 / 多少钱）全都对上了，
     * 总分照样能到 47%，但整段「面膜」在回译里一个字都不剩。
     *
     * 长度 ≥3 的段允许拆开命中：只要过半的 2 字窗口出现在回译里就算回来了
     * （「衣服店」→「服装店」这种半个词重合的情况不该算整段丢失）。
     */
    /**
     * 同义组：回译模型常常换个说法就算「没回来」，但意思其实没丢。
     * 实测「返品したい（退货）」被回译成「归还」，直接判成关键实词丢失，
     * 等于拿黄字冤枉一句正确译文。这里给少数高频场景词留出同义通道，
     * 只收「真的同义」的，绝不把「面膜」和「乳房」这类错译算进来。
     */
    private val SYN: List<List<String>> = listOf(
        listOf("退货", "归还", "退回", "退换", "退款"),
        listOf("打折", "折扣", "减价", "优惠"),
        listOf("便宜", "廉价", "低价", "实惠"),
        listOf("多少钱", "价格", "价位", "几个钱"),
        listOf("便利店", "小卖部", "小商店", "超市"),
        listOf("洗手间", "厕所", "卫生间", "盥洗室"),
        listOf("预约", "预订", "订位"),
        listOf("发票", "收据", "票据"),
        listOf("试穿", "试一下", "试试"),
        listOf("车站", "站点", "站"),
        listOf("最宽", "最大", "最广", "最阔", "宽阔"),
        listOf("宽度", "宽", "幅宽", "阔"),
        listOf("河段", "部分", "地段", "区域", "一段"),
        listOf("儿子", "孩子", "男孩"),
        listOf("玩具枪", "玩具手枪", "枪"),
        listOf("附近", "周边", "周围", "旁边"),
    )

    /** 段 s 算不算回到回译里：直接包含，或同义组里的其他说法出现。 */
    private fun segBack(s: String, nb: String): Boolean {
        if (nb.contains(s)) return true
        for (g in SYN) {
            if (g.any { it == s || (it.length >= 2 && s.contains(it)) }) {
                if (g.any { it != s && it.length >= 2 && nb.contains(it) }) return true
            }
        }
        return false
    }

    fun missingKeys(orig: String, back: String): List<String> {
        val segs = keySegmentsZh(orig)
        if (segs.isEmpty()) return emptyList()
        val nb = norm(back).replace(" ", "")
        val out = ArrayList<String>(2)
        for (s in segs) {
            if (segBack(s, nb)) continue
            if (s.length >= 3) {
                var hit = 0
                var total = 0
                for (i in 0 until s.length - 1) {
                    total++
                    if (nb.contains(s.substring(i, i + 2))) hit++
                }
                if (total > 0 && hit.toFloat() / total >= 0.5f) continue
            }
            out.add(s)
        }
        return out
    }

    /**
     * 译文内部重复度：同一 3 字窗口重复填空的比例（0~1）。
     *
     * 小模型啃长句会掉进复述循环，输出「買いたい、買いたい。」这种
     * 只有半句内容、剩下在打转的译文。这类句子和原句的内容重合度反而很高
     * （截图里 83%），靠相似度永远抓不住，只能查译文自己有没有在打转。
     */
    fun repetition(s: String): Float {
        val n = norm(s).replace(" ", "")
        if (n.length < 6) return 0f
        val cnt = HashMap<String, Int>(n.length)
        var covered = 0
        for (i in 0..n.length - 3) {
            val g = n.substring(i, i + 3)
            val c = (cnt[g] ?: 0) + 1
            cnt[g] = c
            if (c >= 2) covered++
        }
        return covered.toFloat() / (n.length - 2)
    }

    fun grade(score: Float): Int = when {
        score >= TH_OK -> GRADE_OK
        score >= TH_BAD -> GRADE_WARN
        else -> GRADE_BAD
    }

    /**
     * 这句话值不值得上字幕。
     *
     * 空段 / 噪声段会被 SenseVoice 解码成「.」「。」「D。」「」」这种碎片，
     * 界面上就是一条只有标点的字幕，既没用又显得软件坏了。
     * 规则：有效字符（汉字、假名、字母、数字）至少 2 个；同一字符重复成片视为噪声。
     */
    fun isMeaningful(text: String): Boolean {
        val n = norm(text)
        if (n.length < 2) return false
        if (n.length >= 3) {
            var same = 1
            var maxSame = 1
            for (i in 1 until n.length) {
                same = if (n[i] == n[i - 1]) same + 1 else 1
                if (same > maxSame) maxSame = same
            }
            if (maxSame >= 3 && maxSame * 2 > n.length) return false
        }
        return true
    }

    /**
     * 按标点把长句拆成子句，给「整句译崩了就分句重译」用。
     * 小模型在短句上的准确率明显高于长句，所以遇到低分句先拆开重译一次。
     */
    fun splitClauses(s: String): List<String> {
        val out = ArrayList<String>(4)
        val sb = StringBuilder()
        for (c in s) {
            if (c in "，,。.、!！?？;；:：\n") {
                val piece = sb.toString().trim()
                if (norm(piece).length >= 2) out.add(piece)
                sb.setLength(0)
            } else {
                sb.append(c)
            }
        }
        val last = sb.toString().trim()
        if (norm(last).length >= 2) out.add(last)
        return out
    }
}
