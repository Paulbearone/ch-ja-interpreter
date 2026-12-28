package com.jazh.interpreter

import android.content.res.AssetManager

/**
 * 专有名词守卫。
 *
 * 背景：opus-mt 只有 77M 参数、词表约 6.5 万，任何专有名词（公司名、产品型号、
 * 法规名、科室名）都必然落在词表外，解码时变成 unk 被丢弃，字幕上整词消失。
 * 换更大的翻译模型体积翻十倍以上，手机端不现实，所以改用术语表兜底：
 *
 *   - 译前不干预模型（占位符替换容易被模型改写，反而不稳）；
 *   - 译后检查：原文里命中了术语表、但译文里找不到对应中文译名的，就在译文末尾
 *     补一个括号注，保证信息不丢失，用户也能看出这里有个专名。
 *
 * 术语表放在 assets/glossary.tsv，一行一条「日文<TAB>中文」，用户可自行增删。
 */
class TermGuard private constructor(
    private val ja2zh: Map<String, String>,
    /** 必现限定词（中文 → 日文）。原文含中文词时，译文里必须出现对应日文词。 */
    private val critZh2ja: Map<String, String> = emptyMap(),
) {

    private val zh2ja: Map<String, String>

    init {
        val rev = LinkedHashMap<String, String>(ja2zh.size * 2)
        for ((ja, zh) in ja2zh) {
            if (zh.length < 2) continue
            if (!rev.containsKey(zh)) rev[zh] = ja
        }
        zh2ja = rev
    }

    /**
     * 必现限定词漏译检查（中译日）。
     *
     * 「最近的二手电器店在哪里」→「一番近い電気屋はどこですか」，「二手」整词消失，
     * 意思完全变了（二手店≠电器店）。这类定语是小模型最爱吞的东西，
     * 而且只在 2~3 个字，回译打分的损失太小、抓不住，所以单独查。
     *
     * 返回漏掉的日文词（调用方括注到译文末尾），查不到返回空表。
     */
    fun missingModifiers(srcZh: String, ja: String): List<String> {
        if (srcZh.isEmpty() || ja.isEmpty() || critZh2ja.isEmpty()) return emptyList()
        val miss = ArrayList<String>(2)
        for ((zh, jaW) in critZh2ja) {
            if (!srcZh.contains(zh)) continue
            if (ja.contains(jaW)) continue
            miss.add(jaW)
            if (miss.size >= 2) break
        }
        return miss
    }

    /**
     * 同 missingModifiers，但返回**中文**词名，供界面提示用。
     *
     * 为什么需要两个版本：括注补进译文里的是日文说法（对方看得到才有用），
     * 但校验行的读者是中文用户——截图里「限定词未译出：フェイスマスク」
     * 对不懂日语的人等于没说。提示要写「面膜」。
     */
    fun missingModifierNames(srcZh: String, ja: String): List<String> {
        if (srcZh.isEmpty() || ja.isEmpty() || critZh2ja.isEmpty()) return emptyList()
        val miss = ArrayList<String>(2)
        for ((zh, jaW) in critZh2ja) {
            if (!srcZh.contains(zh)) continue
            if (ja.contains(jaW)) continue
            miss.add(zh)
            if (miss.size >= 2) break
        }
        return miss
    }

    /**
     * 日译中后处理：补上被模型丢掉的中文专名。
     *
     * 判定标准刻意保守——只认长度 ≥3 的日文术语，且要求译文中完全不出现该中文译名。
     * 宁可漏补也不误补：误补会在每句话后面挂一串括号，比漏补更难用。
     */
    fun fixJaToZh(srcJa: String, zh: String): String {
        if (zh.isEmpty()) return zh
        val missing = ArrayList<String>(2)
        for ((ja, zhTerm) in ja2zh) {
            if (ja.length < 3) continue
            if (!srcJa.contains(ja)) continue
            if (zh.contains(zhTerm)) continue
            missing.add(zhTerm)
            if (missing.size >= 3) break
        }
        return appendNote(zh, missing)
    }

    /**
     * 有多少个原文术语在译文里「对上了」。
     *
     * 用途：回译校验（BackChecker）偶尔会误判——比如「電気屋」被反向模型译成
     * 「电工」，整句分数掉到个位数，可译文其实是标准说法。这时如果原文的领域词
     * 在译文里能找到对应译名（说明术语表认可这句的译法），就不该标红。
     */
    fun coveredCount(srcZh: String, ja: String): Int {
        if (srcZh.isEmpty() || ja.isEmpty()) return 0
        var n = 0
        for ((zh, jaW) in zh2ja) {
            if (zh.length < 2) continue
            if (srcZh.contains(zh) && ja.contains(jaW)) {
                n++
                if (n >= 2) return n
            }
        }
        return n
    }

    /** 中译日后处理：补上被模型丢掉的日文专名。 */
    fun fixZhToJa(srcZh: String, ja: String): String {
        if (ja.isEmpty()) return ja
        val missing = ArrayList<String>(2)
        for ((zhTerm, jaTerm) in zh2ja) {
            if (zhTerm.length < 3) continue
            if (!srcZh.contains(zhTerm)) continue
            if (ja.contains(jaTerm)) continue
            missing.add(jaTerm)
            if (missing.size >= 3) break
        }
        return appendNote(ja, missing)
    }

    /**
     * 在中文句子里找术语表登记过的名词（取最长匹配）。
     *
     * 供 SlotFill 用：拿到「中文词 → 正确日文写法」才能把「我想买{名词}」这类
     * 框架句直接拼成日文，绕过翻译模型。最长匹配是为了「充电宝」优先于「电池」、
     * 「防晒霜」优先于「防晒」这种包含关系。
     *
     * 只认长度 ≥2 的中文词，避免「水」「伞」这种单字在长句里误命中（「水果」里的「水」）。
     */
    fun longestNoun(srcZh: String): Pair<String, String>? {
        var bestZh: String? = null
        var bestJa: String? = null
        for ((zh, ja) in zh2ja) {
            if (zh.length < 2) continue
            if (!srcZh.contains(zh)) continue
            if (bestZh == null || zh.length > bestZh.length) {
                bestZh = zh
                bestJa = ja
            }
        }
        val z = bestZh ?: return null
        val j = bestJa ?: return null
        return z to j
    }

    private fun appendNote(base: String, notes: List<String>): String {
        if (notes.isEmpty()) return base
        return base + "（" + notes.joinToString("、") + "）"
    }

    companion object {
        private const val ASSET = "glossary.tsv"
        private const val CRITICAL = "critical.tsv"

        /** 从 assets 读取术语表。文件缺失或格式坏掉都不抛异常，退化成空表。 */
        fun load(assets: AssetManager): TermGuard {
            val map = readTsv(assets, ASSET)

            // 必现限定词表（同样格式：日文<TAB>中文），反建成 中文 → 日文
            val crit = LinkedHashMap<String, String>(32)
            for ((ja, zh) in readTsv(assets, CRITICAL)) {
                if (zh.isEmpty() || crit.containsKey(zh)) continue
                crit[zh] = ja
            }
            return TermGuard(map, crit)
        }

        private fun readTsv(assets: AssetManager, name: String): LinkedHashMap<String, String> {
            val map = LinkedHashMap<String, String>(256)
            try {
                assets.open(name).bufferedReader(Charsets.UTF_8).useLines { lines ->
                    for (line in lines) {
                        val s = line.trim()
                        if (s.isEmpty() || s.startsWith("#")) continue
                        val tab = s.indexOf('\t')
                        if (tab <= 0 || tab >= s.length - 1) continue
                        val ja = s.substring(0, tab).trim()
                        val zh = s.substring(tab + 1).trim()
                        if (ja.isEmpty() || zh.isEmpty()) continue
                        map[ja] = zh
                    }
                }
            } catch (_: Exception) {
                // 词表是增强项，读不到不影响主流程
            }
            return map
        }

        fun empty(): TermGuard = TermGuard(emptyMap())
    }

    val size: Int get() = ja2zh.size
    val critSize: Int get() = critZh2ja.size
}
