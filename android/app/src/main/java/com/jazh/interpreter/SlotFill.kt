package com.jazh.interpreter

/**
 * 槽位填充：把「常用的说法框架 × 术语表里的名词」直接拼成地道日文，不经过翻译模型。
 *
 * 为什么需要它（v2.3）：
 * 短句直出表（phrase_zh_ja.tsv）只能覆盖「一字不差」的整句；用户真实说的句子是
 * 「我想买个面膜」「这个防晒多少钱」「有充电宝吗」「去东京站怎么走」这种
 * 「框架 + 名词」的组合，整句表永远追不上。而小模型恰好在这一类上错得最狠：
 *   我想买个面膜 → このおっぱい買いたい（把面膜译成胸部）
 *   这个可以免税吗 → Is this taxable（中日版是「税金がかかりますか」，意思正好反）
 *
 * 反过来，这类句子的语法是固定的、名词是封闭的，只要能拿到「名词的正确日文」，
 * 整句就是确定性的，不需要任何模型。所以：
 *   框架（有限、人工写死） × 名词（术语表，可无限扩） = 覆盖绝大多数购物/交通句
 *
 * 保守原则（非常重要）：
 *   · 只认「去掉标点后，名词前后剩下的部分完全等于白名单」的句子，
 *     多一个字都不拼——拼错语法的日文比译错更丢人。
 *   · 名词必须命中术语表，且日文长度 ≥2；拿不到正确写法就返回 null 交给模型。
 *
 * 这就是「最常用的都预设进去」的正确形态：预设的是**句式和词**，不是一句句死记。
 */
object SlotFill {

    /** 归一：去空白与标点，保留汉字假名与字母数字。 */
    private fun norm(s: String): String {
        val sb = StringBuilder(s.length)
        for (c in s) {
            if (c.isWhitespace()) continue
            if (c in "。，、？！．.,?!:：;；「」『』（）()~～…·—－-") continue
            sb.append(c)
        }
        return sb.toString()
    }

    /** 买：我想买 / 我要买 / 买个 / 给我 等 */
    private val BUY_BEFORE = setOf(
        "我想买", "我要买", "我想买个", "我要买个", "买个", "买一个", "买",
        "给我", "请给我", "帮我拿", "帮我买", "麻烦给我", "麻烦拿", "来一个", "来个",
    )

    /** 指代：这个 / 那个 / 这只 */
    private val DEMO_BEFORE = setOf("这个", "这", "那个", "那", "这只", "这瓶", "这包", "这款")

    /** 问价 */
    private val PRICE_AFTER = setOf("多少钱", "多钱", "几块钱", "怎么卖", "什么价格", "价格是多少")

    /** 问有没有 */
    private val EXIST_BEFORE = setOf("有", "有没有", "哪有", "哪里有", "哪儿有")
    private val EXIST_AFTER = setOf("吗", "没有", "卖吗", "有卖吗", "有吗", "")

    /** 问位置 */
    private val WHERE_AFTER = setOf("在哪里", "在哪", "在哪儿", "在哪呢", "在哪里呢")

    /** 去某地 */
    private val GO_BEFORE = setOf("去", "到", "我要去", "我想去", "怎么去", "怎么走到", "从这去")
    private val HOW_AFTER = setOf("怎么走", "怎么去", "远吗", "远不远", "要多久", "坐什么车")

    /** 能不能 */
    private val CAN_BEFORE = setOf("可以", "能", "能用", "可以用", "可以刷", "能刷")
    private val CAN_AFTER = setOf("吗", "吧", "么", "吗呢")

    /** 要一个：来一份 / 一份 */
    private val ORDER_BEFORE = setOf("我要", "来一份", "来一个", "来一杯", "来一碗", "一份", "一杯", "一碗")

    /**
     * 中文 → 日文。命中返回句子，否则 null（调用方继续走短语表/模型）。
     */
    fun zhToJa(src: String, terms: TermGuard): String? {
        val s = norm(src)
        if (s.length < 2) return null
        val hit = terms.longestNoun(s) ?: return null
        val (zh, ja) = hit
        val at = s.indexOf(zh)
        if (at < 0) return null
        val before = s.substring(0, at)
        val after = s.substring(at + zh.length)

        // 买
        if (before in BUY_BEFORE && after.isEmpty()) return "${ja}をください"
        if (before in BUY_BEFORE && after in PRICE_AFTER) return "${ja}はいくらですか"
        if (before in BUY_BEFORE && after == "可以吗") return "${ja}を買えますか"

        // 指代 + 问价 / 问有没有
        if (before in DEMO_BEFORE && after in PRICE_AFTER) return "この${ja}はいくらですか"
        if (before in DEMO_BEFORE && (after in EXIST_AFTER || after == "有吗")) return "この${ja}はありますか"
        if (before in DEMO_BEFORE && after.isEmpty()) return "これは${ja}ですか"

        // 裸问价 / 裸问有没有 / 裸问位置（"面膜多少钱"、"充电宝有吗"、"洗手间在哪"）
        if (before.isEmpty() && after in PRICE_AFTER) return "${ja}はいくらですか"
        if ((before in EXIST_BEFORE) && (after in EXIST_AFTER)) return "${ja}はありますか"
        if (before.isEmpty() && after in WHERE_AFTER) return "${ja}はどこですか"
        if (before in EXIST_BEFORE && after in WHERE_AFTER) return "${ja}はどこですか"

        // 去某地
        if (before in GO_BEFORE && after in HOW_AFTER) return "${ja}へはどう行きますか"
        if (before in GO_BEFORE && after in WHERE_AFTER) return "${ja}はどこですか"
        if (before in GO_BEFORE && after.isEmpty()) return "${ja}へ行きます"

        // 能不能
        if (before in CAN_BEFORE && after in CAN_AFTER) return "${ja}はできますか"
        if (before.isEmpty() && after == "可以吗") return "${ja}はできますか"

        // 点单：我要咖啡 / 来一份便当
        if (before in ORDER_BEFORE && after.isEmpty()) return "${ja}をお願いします"

        return null
    }
}
