package com.jazh.interpreter

import org.json.JSONObject
import java.io.File
import java.text.Normalizer

/**
 * SentencePiece unigram 分词的纯 Java/Kotlin 实现。
 *
 * 安卓上没法直接用 sentencepiece 的 native 库（没有对应 ABI 的 .so），
 * 所以这里只依赖两样东西：
 *   sp_vocab.json  —— 从 .spm 导出的 piece 与分数
 *   vocab.json     —— Marian 的 token → id 映射
 * 用 Viterbi 求最优切分，和 SentencePiece 的原生行为一致。
 */
class SpTokenizer private constructor(
    pieces: List<String>,
    scores: List<Float>,
    private val vocab: Map<String, Int>,
) {
    private val scoreOf = HashMap<String, Float>(pieces.size * 2)
    private val idOf = HashMap<String, Int>(pieces.size * 3)
    private val pieceOf = HashMap<Int, String>(pieces.size * 3)
    private var maxPieceLen = 1

    var eosId = 0
    var padId = 65000
    var unkId = 1
    var decoderStartId = 65000

    /**
     * 最近一次 decode 里被丢弃的 unk 个数。
     *
     * unk 意味着「模型认识这个位置该有内容，但词表里没有对应 token」，落在这里的
     * 绝大多数就是专有名词、型号、缩写。旧版本静默跳过，字幕上表现为句子通顺但
     * 少了一块，看不出问题在哪。暴露出来是为了让调用方能在字幕上标记，
     * 也让使用者一眼知道该往术语表里补哪个词。
     */
    var lastUnkCount = 0
        private set

    init {
        for (i in pieces.indices) {
            val p = pieces[i]
            if (!scoreOf.containsKey(p)) scoreOf[p] = scores[i]
            if (p.length > maxPieceLen) maxPieceLen = p.length
        }
        for ((token, id) in vocab) {
            idOf[token] = id
            if (!pieceOf.containsKey(id)) pieceOf[id] = token
            if (token.length > maxPieceLen) maxPieceLen = token.length
        }
        // 这里原来硬截断到 20：词表里一旦存在更长的 piece，Viterbi 永远不会尝试它，
        // 该 piece 覆盖的文本会被切碎甚至变成 unk，译文劣化且不报任何错。
        // 本模型实测最长 16，但那是数据保证不是代码保证，换模型就会踩。
        // 现在按词表真实长度取，只留一个明显安全的上限防病态数据拖慢 Viterbi。
        if (maxPieceLen > 64) maxPieceLen = 64
    }

    /** 归一化：NFKC + 空格换 ▁ + 句首补 ▁，与 SentencePiece 的 nmt_nfkc 一致。 */
    private fun normalize(text: String): String {
        var t = Normalizer.normalize(text, Normalizer.Form.NFKC)
        t = t.trim()
        t = t.replace('\u3000', ' ')
        t = t.replace(Regex("\\s+"), " ")
        t = t.replace(" ", "\u2581")
        return "\u2581$t"
    }

    /** Viterbi 求最高分切分，返回 piece 列表。 */
    private fun segment(text: String): List<String> {
        val n = text.length
        if (n == 0) return emptyList()
        val best = FloatArray(n + 1) { Float.NEGATIVE_INFINITY }
        val back = IntArray(n + 1) { -1 }
        val minScore = (scoreOf.values.minOrNull() ?: -10f) - 8f
        best[0] = 0f

        for (i in 0 until n) {
            if (best[i] == Float.NEGATIVE_INFINITY) continue
            val limit = minOf(maxPieceLen, n - i)
            for (len in limit downTo 1) {
                val sub = text.substring(i, i + len)
                val sc = scoreOf[sub] ?: continue
                val cand = best[i] + sc
                if (cand > best[i + len]) {
                    best[i + len] = cand
                    back[i + len] = i
                }
            }
            // 单字符兜底，保证路径连通
            val unk = best[i] + minScore
            if (unk > best[i + 1]) {
                best[i + 1] = unk
                back[i + 1] = i
            }
        }

        if (back[n] == -1) return emptyList()
        val out = ArrayList<String>(n / 2 + 2)
        var pos = n
        while (pos > 0) {
            val start = back[pos]
            if (start < 0) break
            out.add(text.substring(start, pos))
            pos = start
        }
        out.reverse()
        return out
    }

    /** 文本 → token id 序列（含句尾 eos）。 */
    fun encode(text: String, appendEos: Boolean = true): IntArray {
        val pieces = segment(normalize(text))
        val ids = ArrayList<Int>(pieces.size + 1)
        for (p in pieces) {
            ids.add(idOf[p] ?: unkId)
        }
        if (appendEos) ids.add(eosId)
        return ids.toIntArray()
    }

    /** token id 序列 → 文本。 */
    fun decode(ids: IntArray): String {
        val sb = StringBuilder()
        var unkCount = 0
        for (id in ids) {
            if (id == padId || id == eosId) continue
            if (id == unkId) {
                // 原来这里静默跳过：输出里出现 unk 会凭空少字，
                // 表现为"句子读得通但意思缺半句"，外层完全看不出来。
                unkCount++
                continue
            }
            val piece = pieceOf[id] ?: continue
            sb.append(piece)
        }
        if (unkCount > 0) {
            println("SpTokenizer: 本句输出含 $unkCount 个 unk（译文可能缺字）")
        }
        lastUnkCount = unkCount
        return sb.toString()
            .replace('\u2581', ' ')
            .trim()
            .replace(Regex("\\s+"), " ")
    }

    /** 读取 id → piece，供解码时做增量显示。 */
    fun piece(id: Int): String? = pieceOf[id]

    companion object {
        fun load(spVocabJson: File, vocabJson: File, configJson: File? = null): SpTokenizer {
            val spObj = JSONObject(spVocabJson.readText())
            val piecesArr = spObj.getJSONArray("pieces")
            val scoresArr = spObj.getJSONArray("scores")
            val pieces = ArrayList<String>(piecesArr.length())
            val scores = ArrayList<Float>(scoresArr.length())
            for (i in 0 until piecesArr.length()) {
                pieces.add(piecesArr.getString(i))
                scores.add(scoresArr.getDouble(i).toFloat())
            }
            val vocabObj = JSONObject(vocabJson.readText())
            val vocab = HashMap<String, Int>(vocabObj.length() * 2)
            val keys = vocabObj.keys()
            while (keys.hasNext()) {
                val k = keys.next()
                vocab[k] = vocabObj.getInt(k)
            }
            val tok = SpTokenizer(pieces, scores, vocab)
            tok.eosId = vocab["</s>"] ?: 0
            tok.unkId = vocab["<unk>"] ?: 1
            tok.padId = vocab["<pad>"] ?: 65000

            // 用 null 表示"配置里根本没写"。不能用 0 当哨兵——0 是合法的 token id，
            // 原写法会把一个合法的 0 覆盖成 padId，解码从错误的 token 起步、输出乱码且无报错。
            var ds: Int? = null
            if (configJson != null && configJson.exists()) {
                try {
                    val cfg = JSONObject(configJson.readText())
                    ds = when {
                        cfg.has("decoder_start_token_id") -> cfg.getInt("decoder_start_token_id")
                        cfg.has("eos_token_id") -> cfg.getInt("eos_token_id")
                        else -> null
                    }
                } catch (_: Exception) {
                }
            }
            tok.decoderStartId = ds ?: tok.padId
            return tok
        }
    }
}
