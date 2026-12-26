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

    init {
        for (i in pieces.indices) {
            val p = pieces[i]
            if (!scoreOf.containsKey(p)) scoreOf[p] = scores[i]
            val len = p.length
            if (len > maxPieceLen) maxPieceLen = len
        }
        if (maxPieceLen > 20) maxPieceLen = 20
        for ((token, id) in vocab) {
            idOf[token] = id
            if (!pieceOf.containsKey(id)) pieceOf[id] = token
            val len = token.length
            if (len in 2..20 && len > maxPieceLen) maxPieceLen = len
        }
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
        for (id in ids) {
            if (id == padId || id == eosId || id == unkId) continue
            val piece = pieceOf[id] ?: continue
            sb.append(piece)
        }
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
            if (configJson != null && configJson.exists()) {
                try {
                    val cfg = JSONObject(configJson.readText())
                    if (cfg.has("decoder_start_token_id")) {
                        tok.decoderStartId = cfg.getInt("decoder_start_token_id")
                    } else if (cfg.has("eos_token_id")) {
                        tok.decoderStartId = cfg.getInt("eos_token_id")
                    }
                } catch (_: Exception) {
                }
            }
            if (tok.decoderStartId == 0 && tok.padId != 0) tok.decoderStartId = tok.padId
            return tok
        }
    }
}
