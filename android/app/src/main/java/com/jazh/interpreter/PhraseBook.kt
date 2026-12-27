package com.jazh.interpreter

import android.content.res.AssetManager

/**
 * 高频短句对照表：命中就直接出标准译文，不经过翻译模型。
 *
 * 为什么需要这张表：opus-mt 这类 6 层小模型在「孤立短语」上会稳定地出错，
 * 而且错法不是随机乱码、是词表学错了，调解码参数救不回来。实测：
 *   ありがとう            → 苍苍苍      （beam search 4 也是苍苍苍，加句号变晓晓晓）
 *   お会計お願いします      → 请给我账户   （应是「请结账」）
 *   可以刷卡吗            → カードを塗れますか（应是 カードは使えますか）
 * 8 字以内的日常短句恰好是这类错误最集中的区间，也正是面对面交流出现频率最高的一类。
 * 日常场景（问候、问价、点餐、问路、求助）用人工对照表兜住，模型只管长句。
 */
class PhraseBook private constructor(
    private val zhToJa: Map<String, String>,
    private val jaToZh: Map<String, String>,
) {
    val size: Int get() = zhToJa.size

    /**
     * 只在短句上查表（归一化后 ≤ 14 字符）。
     * 长句交给模型：短语表一旦把长句截成短语反而是灾难。
     */
    fun lookup(srcLang: String, text: String): String? {
        val k = norm(text)
        if (k.length > 14) return null
        val map = if (srcLang == "zh") zhToJa else jaToZh
        map[k]?.let { return it }
        // 短形式兜底：识别结果经常丢句尾——日语掉「ですか」「ください」，
        // 中文掉「吗」「了」。实测「トイレはどこ」在 262 条表里一条都命不中，
        // 而「トイレはどこですか」就在表里。只接受「源句是表项前缀且差 ≤4 字」，
        // 取差得最少的那条，避免「水」这种一个词就去匹配整句。
        if (k.length < 2) return null
        var bestVal: String? = null
        var bestDiff = 5
        for ((key, v) in map) {
            if (key.length - k.length !in 1 until bestDiff) continue
            if (!key.startsWith(k)) continue
            bestDiff = key.length - k.length
            bestVal = v
        }
        return bestVal
    }

    companion object {
        /** 去掉空白与两端标点，只留实义字符，让「多少钱？」和「多少钱」都能命中。 */
        private fun norm(s: String): String {
            val sb = StringBuilder(s.length)
            for (c in s) {
                if (c.isWhitespace()) continue
                if (c in "。，、？！．.,?!:：;；「」『』（）()~～…·") continue
                sb.append(c)
            }
            return sb.toString()
        }

        fun load(assets: AssetManager, name: String): PhraseBook? {
            return try {
                val zhToJa = HashMap<String, String>(600)
                val jaToZh = HashMap<String, String>(600)
                assets.open(name).bufferedReader().forEachLine { line ->
                    if (line.isBlank() || line.startsWith("#")) return@forEachLine
                    val p = line.split('\t')
                    if (p.size < 2) return@forEachLine
                    val zh = norm(p[0])
                    val ja = norm(p[1])
                    if (zh.isNotEmpty() && ja.isNotEmpty()) {
                        zhToJa.putIfAbsent(zh, p[1].trim())
                        jaToZh.putIfAbsent(ja, p[0].trim())
                    }
                }
                if (zhToJa.isEmpty()) null else PhraseBook(zhToJa, jaToZh)
            } catch (e: Exception) {
                println("PhraseBook 加载失败: ${e.message}")
                null
            }
        }
    }
}
