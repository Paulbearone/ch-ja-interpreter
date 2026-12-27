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
class TermGuard private constructor(private val ja2zh: Map<String, String>) {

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

    private fun appendNote(base: String, notes: List<String>): String {
        if (notes.isEmpty()) return base
        return base + "（" + notes.joinToString("、") + "）"
    }

    companion object {
        private const val ASSET = "glossary.tsv"

        /** 从 assets 读取术语表。文件缺失或格式坏掉都不抛异常，退化成空表。 */
        fun load(assets: AssetManager): TermGuard {
            val map = LinkedHashMap<String, String>(256)
            try {
                assets.open(ASSET).bufferedReader(Charsets.UTF_8).useLines { lines ->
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
                // 术语表是增强项，读不到不影响主流程
            }
            return TermGuard(map)
        }

        fun empty(): TermGuard = TermGuard(emptyMap())
    }

    val size: Int get() = ja2zh.size
}
