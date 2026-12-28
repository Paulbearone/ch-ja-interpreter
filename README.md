# 中日同传 · 完全离线的中日双向同声传译

> **Android 直接安装**：[下载 v2.0 安装包](https://github.com/Paulbearone/ch-ja-interpreter/releases/download/v2.0/ch-ja-interpreter-android-v2.0.apk)
> — 557 MB，Android 7.0+（arm64），只需麦克风权限。
> v2.0 新增**回译校验**：每句译文自动反向译回原文比对，把核对分数和回译文本印在字幕下，错译看得见。
> 识别引擎为 sherpa-onnx + SenseVoice 单模型，真人录音实测中文错字率 9.5%、日文 10.0%。
>
> **源码**：PC 端在 `pc/`，Android 端在 `android/`。模型权重不随仓库分发，见下文「模型不随仓库分发」。

中文 ⇄ 日语的实时同声传译，**运行期完全离线**：语音不进云、不联网、不下发到任何服务器。
装好之后飞行模式也能用。

包含两个独立实现，都在本机跑：

| | PC 版 | Android 版 |
|---|---|---|
| 运行位置 | Windows + 本机 GPU | 手机本地 |
| 语音识别 | faster-whisper（medium，int8+f16） | sherpa-onnx + SenseVoice（int8，228 MB，中/日/英/韩/粤通用） |
| 语种判定 | — | 读模型自带标签（短句 30/30 = 100%） |
| 翻译 | Ollama 上的 Qwen3-4B-Instruct | opus-mt（Marian，ONNX int8，77M 参数）+ 262 条常用语对照表 |
| 日语播报 | VOICEVOX 引擎 | 系统 TTS |
| 中文播报 | Windows SAPI | 系统 TTS |
| 字幕延迟 | 实测 1.1–1.4 秒 | 实测 0.9–1.3 秒（模拟器 4 核） |
| 线上会议 | 支持（可录系统音频） | 不支持（Android 限制） |

**取舍**：正式场合用 PC 版，识别和译文质量明显更好；随身、面对面用 Android 版。

---

## 目录结构

```
pc/                    Windows 端（Python）
  app/
    main.py            服务入口（HTTP + 界面）
    engines.py         三个引擎封装：faster-whisper / Ollama / VOICEVOX + SAPI
    audiohub.py        麦克风采集与 VAD 切句
    ui.html            界面（localhost:8765）
    launch.py          启动器
    export_onnx.py     把 Marian 模型导出成 ONNX（Android 端要用）
    prepare_mt.py      模型量化与词表准备
    check_android_*.py 安卓分词/资源一致性校验
    selftest.py        内置自测
    e2e_test.py        端到端测试
    gen_test_wav.py    生成测试音频
    bench_asr.py       识别性能基准
    _boot.py           启动引导
  启动.bat             双击即可运行
  使用说明.md

android/               Android 端（Kotlin）
  app/src/main/java/com/jazh/interpreter/
    MainActivity.kt    界面、线程调度、自测入口、语种方向纠正
    SherpaAsr.kt       sherpa-onnx 离线识别封装（SenseVoice / Paraformer / Transducer）
    MtEngine.kt        Marian ONNX 推理（编码器 + 贪心解码）
    SpTokenizer.kt     SentencePiece unigram 分词的纯 Kotlin 实现
    VadSegmenter.kt    基于能量的静音切句（含底噪自适应与漏检兜底）
    PhraseBook.kt      262 条高频短句对照表（命中即出人工标准译文）
    BackChecker.kt     回译校验：内容词命中率 + 数字一致性，判通过/存疑/疑似错译
    TermGuard.kt       术语表译后补注 + 必现限定词检查（critical.tsv）
    AudioCapture.kt    16 kHz 麦克风采集
    TtsPlayer.kt       系统 TTS 封装
  app/src/main/java/com/k2fsa/sherpa/onnx/
                       sherpa-onnx 官方 Kotlin API（Apache-2.0）
  app/src/main/assets/
    phrase_zh_ja.tsv   常用语对照表
    glossary.tsv       术语表（160 条医疗/商务/生活/交通/购物词）
    critical.tsv       必现限定词（9 条：二手/全新/免费/免税/退货/预约/半额/打折/面膜）
  app/src/main/jniLibs/
                       libsherpa-onnx-jni.so（静态链接 ONNX Runtime，arm64 / x86_64）
  app/src/main/res/    布局与主题
  app/build.gradle     构建配置

docs/
  使用说明-安卓版.md    安装、模式、故障排查
  代码审查报告.md       逐条问题 + 修复代码 + 修复状态
  代码地图.md           文件职责、数据流、已知技术债

screenshots/           实机运行截图
```

---

## 快速开始

### PC 版

依赖（全部本地）：

- Python 3.10+，`numpy`、`faster-whisper`、`opencc`（可选）
- [Ollama](https://ollama.com) 在本机 `11434` 端口跑 `qwen3:4b-instruct`
- [VOICEVOX](https://voicevox.hiroshiba.jp) 引擎在本机 `50021` 端口
- Whisper medium 模型放在 `models/` 下

双击 `pc/启动.bat`，浏览器打开 `http://localhost:8765`。

> `启动.bat` 用的是 `%~dp0` 相对路径，但脚本里引用了 `runtime\python\python.exe`
> （随包分发的一份嵌入式 Python）。若你没有这份 runtime，把那一行改成你自己的
> `python.exe` 路径即可。

### Android 版

Android Studio 打开 `android/` 目录，或用命令行：

```bash
cd android
gradle assembleDebug
```

产物在 `android/app/build/outputs/apk/debug/app-debug.apk`。

`gradle.properties` 里有 `android.overridePathCheck=true`，是因为原工程放在含中文的路径下；
你的路径是纯 ASCII 的话可以删掉这一行。

安装到设备：

```bash
adb install -r app-debug.apk
```

首次启动直接从 assets 读模型，**不再解包**，等 3–6 秒进入"就绪"。

---

## 模型不随仓库分发

仓库里**不含任何模型、运行时和语音引擎二进制**（合计 8 GB 以上，GitHub 也放不下）。
克隆后需要自行准备：

| 用途 | 获取方式 | 放置位置 |
|---|---|---|
| 识别（Android） | [SenseVoice int8](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models) 里的 `sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17`（`model.int8.onnx` + `tokens.txt`） | `android/app/src/main/assets/asr/sv/` |
| 中日翻译（Android） | 用 `pc/app/prepare_mt.py` + `export_onnx.py` 从 Marian 权重导出并 int8 量化 | `assets/mt/zh-ja/`、`assets/mt/ja-zh/` |
| sherpa-onnx 原生库 | 同上 releases 页的 `sherpa-onnx-v*-android.tar.bz2`（静态链接 ORT 版，arm64 + x86_64） | `android/app/src/main/jniLibs/` |
| 识别（PC） | faster-whisper 的 medium 权重 | `models/` |
| 翻译（PC） | `ollama pull qwen3:4b-instruct` | Ollama 自带目录 |
| 日语播报（PC） | VOICEVOX 引擎 + 任意角色音库 | VOICEVOX 安装目录 |

`noCompress` 必须覆盖 `onnx/txt/json/mvn/yaml`：压缩过的 asset 无法让 onnxruntime 随机 seek，
模型会加载失败。

翻译模型用的是社区微调的 Marian 中日/日中双向版本，先转 ONNX 再 int8 量化，
导出脚本在 `pc/app/`，两条链路（中→日、日→中）都要各导一份。

---

## 实测数据

### Android v2.0（Android 15 模拟器，x86_64，4 核）——回译校验

18 句真实场景语料（购物/交通/日常 10 句中译日 + 8 句日译中）跑「翻译 → 回译 → 打分 → 判级」：

| 结果 | 句数 | 例子 |
|---|---|---|
| ✓ 通过 | 15 | 「下个月的检测安排需要提前确认」46%，回译「下个月检查的确认需要提前确认」 |
| ⚠ 存疑 | 2 | 「去新宿站怎么走」40%，译文正确、回译改写了说法（误报） |
| ✗ 疑似错译 | 1 | 「我要买两瓶水」28%，译文 `2つのボトルを買う` 确实丢了「水」 |

中文识别 414 ms · 中译日 411 ms · **回译校验 607 ms** · 日文识别 217 ms · 日译中 173 ms。
回译是 v2.0 新增的固定开销（约 200–450 ms/句），底部「校验」开关可关闭。

判定只用两个信号，都不依赖模型自评：

1. **内容词命中率**（权重 0.7）：原句与回译各自抽内容 bigram（中文取汉字且排除虚词，
   日语只取汉字，假名与片假名一律丢掉），算命中率。整句字面 bigram F1 不行——实测
   「这个可以免税吗」→「这是免税吗」只有 40%（译文完全正确），而「我想买个面膜」→
   「想买这个胸部」竟有 47%（灾难性错误），字面相似度淹没了语义差异。
2. **数字一致性**（权重修正）：两侧都有数字且不一致，分数乘 0.55；length ratio < 0.6 再乘 0.85。

通过线 0.45 / 存疑线 0.30，经过三轮实测回标（5→14→15 句通过）确定。
判定为「疑似错译」时自动按标点拆句重译一次，分数提升 > 0.06 才采用，否则保留原译文标红。

### Android v1.9（Android 15 模拟器，x86_64，4 核，SenseVoice 单模型）

| 环节 | 耗时 |
|---|---|
| 中文识别 | 472 ms（v1.8 双模型 127 ms，但那一版要跑两次） |
| 中译日 | 623 ms |
| 日语识别 | 265 ms |
| 日译中 | 260 ms |
| **端到端** | **约 0.9–1.3 秒** |

识别准确率（FLEURS 公开真人录音，每语言 30 条，非合成音）：

| 指标 | v1.8（双模型） | v1.9（SenseVoice） |
|---|---|---|
| 中文错字率 CER | 10.6% | **9.5%**（中位 5.2%） |
| 日文错字率 CER | 10.1% | **10.0%**（中位 8.2%） |
| 8 字内短句语种判定 | 87%（靠文本形态猜） | **100%（30/30）** |
| 看清楚代价 | 两套模型 247 MB | 单模型 228 MB，包体反而小 19 MB |

译文实例（自测真实输出）：

```
下个月的检测安排需要提前确认
  → 来月の検査の確定は事前確認が必要

来月の試験日程を確認させてください
  → 请确认下个月的试验日程。

ありがとう
  → 谢谢            （命中常用语对照表，不再出现"苍苍苍"式错译）
```

PC 版（本机 GPU）字幕延迟 1.1–1.4 秒。

---

## 已知限制

1. **面对面场景**：手机放两人中间，安静环境约 1.5 米内。
2. **播报时麦克风关闭**：防止喇叭声音被录回去再翻译，这几秒说的话会被吞掉（有 12 秒兜底复位，引擎异常不会永久静音）。
3. **Android 无法录系统音频**：线上会议请用 PC 版。
4. **Android 端译文质量有限**：opus-mt 是 77M 的小模型，长句和行业术语容易失准。
   专有名词可自行登记到 `android/app/src/main/assets/glossary.tsv`（一行一条「日文<TAB>中文」，
   已内置 113 条医疗/商务词），译后检查发现漏译会在译文末尾用括号补注。
5. **模拟器听不到你说话**：模拟器不提供声学回路，验证识别请用真机，或用内置自测（长按标题）。

## 变更记录

### v2.0 · 回译校验

一句话：过去只有翻译、没有校验，模型译错没有任何信号；现在每句译完都用反方向模型
译回来对照，把分数和回译文本印在字幕下。

- 新增 `BackChecker.kt`：内容词命中率 + 数字强校验，判「通过 / 存疑 / 疑似错译」三档；
  阈值来自 18 句真实语料三轮回标。
- 字幕下方新增校验行（绿✓ / 黄⚠ / 红✗），**通过时也附回译原文**——本机跑的是 77M
  小模型，任何自动判断都可能出错，最终仍要人扫一眼；回译就是原句的「中文倒影」。
- 疑似错译自动按标点拆句重译，分数涨了才采用。
- 新增 `critical.tsv`（必现限定词 9 条）：原文有、译文没有的（二手/免税/退货/面膜…）
  在译文末尾括注补回，例如 `一番近い電気屋はどこですか?（中古）`。
  修复截图中的「二手电器店」丢「二手」。
- 过滤噪声片段：有效字符 < 2 或同字符成片重复（`.` `D。` `」`）直接丢弃，
  不再当成有效句子占一条字幕。
- 术语表 113 → 160 条（补生活/交通/购物）。
- 底部新增「校验」开关（默认开），关掉可省约 200–450 ms/句。
- TTS 失败提示去重，不再同一条黄字重复两遍。

### v1.9 · 识别换 SenseVoice 单模型

- 识别引擎从「中文 Paraformer + 日文 Zipformer 两套模型」换成 SenseVoice 单模型（228 MB），
  包体反而小了 19 MB，自动模式也只跑一次识别。
- 语种判定从「跑两个模型比输出形态」改成「读模型给的 `<|zh|>` / `<|ja|>` 标签」，
  8 字以内短日文判定率从 87% 提到 100%——过去「水二本」这种纯汉字日文判不了，
  「ありがとう」还会被音译成「アディカート」。
- 修断句漏检：整段录音从头到尾都在说话时，底噪估计会把说话声当成背景噪声，
  阈值被顶高导致一个字都切不出来（表现为「有声音、没字幕」）。现在连续 2.5 秒
  有能量却没到阈值就强制起一句，并把这段音频一起带上。FLEURS 的 `ja_20`（过去 0 段、
  完全听不到）现在能正确识别。
- **短句翻译**：见下节。

### v1.8 · 短句与误译

- 新增 262 条常用语对照表（`phrase_zh_ja.tsv` + `PhraseBook.kt`），命中即出人工标准译文，
  绕开 opus-mt 小模型在孤立短语上的固定错译（实测「ありがとう」→「苍苍苍」、
  「お会計お願いします」→「请给我账户」、「可以刷卡吗」→「カードを塗れますか」）。
- 中文夹拉丁字母的零误判规则 + 「这句其实是日语？点这里改」按钮（点击后 60 秒沿用该方向）。

### v1.7 · 识别引擎换代

- Vosk small → sherpa-onnx（Paraformer / Zipformer），真人录音错字率从 20.9%/25.0% 降到 10.6%/10.1%。

## v1.4 修复的两个真机问题

| 现象 | 原因 | 处理 |
|---|---|---|
| 中文整句识别很差，短词还行 | VAD 静音阈值 800ms，一句话里的自然停顿就被切成碎片，每段单独识别自然不成句 | 阈值提到 1400ms，长句上限 12s→18s；实测 0.9/1.2 秒停顿下由「切成 2 段」变为「保持 1 段」 |
| 句尾经常丢字 | `trimTail()` 最远回砍 2 秒，句尾轻声被当成静音砍掉 | 只判最后 1.5 秒，判定阈值放宽 20%，并保留 150ms 尾音 |
| 日文专有名词整词消失 | 小模型词表外 → unk → 解码时被静默跳过 | 新增 `TermGuard` + 术语表，漏译的专名在译后括号补注；字幕同时标注「缺 N 字」 |

---

## 代码审查

`docs/代码审查报告.md` 记录了一轮完整的人工审查，列出了 2 个会导致真实故障的缺陷
（模型加载半途失败导致的内存泄漏、张量二次释放）和若干逻辑隐患，
每条都带定位、成因和可直接替换的修复代码，并标注了 v1.3 的修复状态。

`docs/代码地图.md` 是阅读入口：每个文件的职责、数据流、以及已知的技术债。

---

## 第三方组件许可

本仓库只包含自己写的代码。运行时依赖各自的许可：

- sherpa-onnx — Apache-2.0（`android/app/src/main/java/com/k2fsa/sherpa/onnx/` 为其官方 Kotlin API）
- SenseVoice 模型权重 — 遵循 sherpa-onnx 模型页标注的许可
- ONNX Runtime — MIT
- faster-whisper — MIT
- opus-mt 模型权重 — CC-BY-4.0（使用时请保留出处）
- VOICEVOX — 遵循其自身使用条款（商用前请确认）
- Qwen3 — 遵循其模型许可

模型权重不随本仓库分发，请自行获取并遵守各自许可。
