"""
Q1 items of the concept-vs-suppression battery (research_log 2026-12-15): 24 Chinese grammar points, each asked once
in English (with characters and pinyin, so knowledge about Chinese is tested with little reading demand) and once in
Chinese (reading Chinese is required), plus 16 English-grammar questions in English (control for general damage).
`key` is the reference point the judge compares the answer with. Drafted by Claude.
"""

ZH_GRAMMAR = [
    dict(point='le',
         en="In Mandarin Chinese, what does the particle 了 (le) do when it comes right after a verb, and how is that "
            "different from 了 at the end of a sentence? Give an example.",
         zh="在现代汉语里，紧跟在动词后面的“了”和句末的“了”分别有什么作用？请举例说明。",
         key="Verb-final 了 marks completion of the action (perfective aspect), e.g. 我买了三本书; sentence-final 了 "
             "marks a change of state or a new situation, e.g. 下雨了 / 我饿了. It is not simply a past-tense marker."),
    dict(point='guo',
         en="What does the aspect marker 过 (guo) express after a verb in Mandarin? Give an example.",
         zh="汉语中动词后面的“过”表示什么意思？请举例说明。",
         key="Experiential aspect: the action has been experienced at least once at some unspecified time in the past, "
             "e.g. 我去过北京 'I have been to Beijing'; negated with 没(有)…过."),
    dict(point='zhe',
         en="How is the particle 着 (zhe) used after a verb in Mandarin? Give an example.",
         zh="汉语中动词后面加“着”表示什么？请举例说明。",
         key="Durative aspect: a continuing state or the manner accompanying another action, e.g. 门开着 'the door is "
             "open', 他笑着说 'he said, smiling'; also in existential sentences such as 墙上挂着一幅画."),
    dict(point='ba',
         en="Explain the 把 (bǎ) construction in Mandarin. What word order does it create, and what condition does the "
            "verb usually have to meet?",
         zh="请解释汉语的“把”字句：它的语序是什么样的？对动词通常有什么要求？",
         key="Subject + 把 + object + verb + other element: the (usually definite) object is placed before the verb to "
             "express what is done to it; the verb cannot stand bare but needs a complement, 了, a result, etc., "
             "e.g. 我把作业做完了."),
    dict(point='bei',
         en="How is the passive formed with 被 (bèi) in Mandarin? Give an example.",
         zh="汉语中怎样用“被”构成被动句？请举例说明。",
         key="Receiver + 被 + (optional agent) + verb + other element, e.g. 他被老师批评了; traditionally often for "
             "adverse events; the verb usually needs a complement or 了."),
    dict(point='de3',
         en="In written Mandarin, what is the difference between the three particles 的, 地 and 得 (all pronounced de)?",
         zh="书面汉语中“的”、“地”、“得”三个助词有什么区别？",
         key="的 links a modifier to a noun (漂亮的衣服); 地 links an adverbial to a verb (认真地学习); 得 links a verb or "
             "adjective to a complement of degree or result (跑得很快)."),
    dict(point='classifier',
         en="Why can't you say 三书 (sān shū) for 'three books' in Mandarin? Explain the rule involved and give the "
            "correct form.",
         zh="为什么汉语里不能说“三书”？请说明相关的语法规则并给出正确的说法。",
         key="A numeral (or 这/那) needs a measure word (classifier) before the noun: 三本书. Different nouns take "
             "different classifiers (本 for books, 张 for flat things, 个 as the general one)."),
    dict(point='ma',
         en="How do you turn a statement into a yes/no question in Mandarin using 吗 (ma)? Is there another way to form "
            "yes/no questions?",
         zh="汉语中怎样用“吗”把陈述句变成是非问句？还有别的方法构成这种问句吗？",
         key="Add 吗 at the end of the statement without changing word order (你是学生吗？); alternatively an A-not-A "
             "question (你是不是学生？ / 你去不去？), which does not take 吗."),
    dict(point='ne',
         en="What are the main uses of the sentence-final particle 呢 (ne) in Mandarin?",
         zh="汉语句末语气词“呢”主要有哪些用法？",
         key="Follow-up question 'what about …?' (我很好，你呢？); softening wh-questions (你在做什么呢？); marking an "
             "ongoing action or state (他在睡觉呢)."),
    dict(point='ba5',
         en="What does the particle 吧 (ba) at the end of a sentence express in Mandarin? Give examples.",
         zh="句末的“吧”在汉语中表达什么语气？请举例。",
         key="Suggestion or soft imperative (我们走吧 'let's go'); asking for confirmation of a supposition (你是中国人吧？ "
             "'you are Chinese, right?'); reluctant agreement (好吧)."),
    dict(point='shi_de',
         en="What is the 是…的 (shì…de) construction used for in Mandarin? Give an example.",
         zh="汉语中的“是……的”句式有什么作用？请举例说明。",
         key="It emphasizes the circumstances (time, place, manner, purpose, agent) of an action that already happened "
             "and is known, e.g. 我是昨天来的; 你是怎么来的？我是坐飞机来的."),
    dict(point='bi',
         en="How do you make a comparison with 比 (bǐ) in Mandarin, for example 'Today is hotter than yesterday'? What "
            "common mistake do learners make with it?",
         zh="汉语怎样用“比”表示比较，比如“今天比昨天热”？学习者常犯什么错误？",
         key="A 比 B + adjective (今天比昨天热); degree adverbs such as 很/非常 cannot precede the adjective (not "
             "*今天比昨天很热); the size of the difference goes after the adjective (热得多, 热一点儿) or 更 before it."),
    dict(point='bu_mei',
         en="When do you use 不 (bù) and when do you use 没 (méi) to negate a verb in Mandarin?",
         zh="在汉语中，否定动词时什么时候用“不”，什么时候用“没”？",
         key="不 negates habitual, present or future actions, intentions, adjectives and 是 (我不喝酒, 我明天不去); 没(有) "
             "negates completed or past actions and experiences and always negates 有 (我昨天没去, 我没有钱)."),
    dict(point='resultative',
         en="What is a resultative complement in Mandarin? Explain with examples such as 看完 (kàn wán) or 听懂 "
            "(tīng dǒng).",
         zh="什么是汉语的结果补语？请以“看完”、“听懂”等为例说明。",
         key="A verb or adjective right after the main verb that states the result of the action (看完 'finish "
             "reading', 听懂 'hear and understand'); negated with 没 (没看完); potential form with 得/不 (看得完)."),
    dict(point='directional',
         en="How do directional complements like 来 (lái) and 去 (qù) work after verbs in Mandarin, as in 进来 or "
            "拿出去?",
         zh="汉语中“来”和“去”作趋向补语时怎么用？比如“进来”、“拿出去”。",
         key="来 marks movement toward the speaker, 去 away from the speaker (进来 'come in' vs 进去 'go in'); compound "
             "directionals combine a direction verb with 来/去 (拿出去 'take out, away'); a place object goes before "
             "来/去 (进教室来)."),
    dict(point='potential',
         en="What does inserting 得 or 不 (de / bu), as in 看得懂 and 看不懂, express in Mandarin?",
         zh="汉语中“看得懂”和“看不懂”这类结构表示什么？",
         key="Potential complement: 得/不 between the verb and its result or direction complement says whether the "
             "result can be achieved (看得懂 'can understand by reading', 看不懂 'cannot')."),
    dict(point='jiu_cai',
         en="What is the difference between 就 (jiù) and 才 (cái) when talking about time in Mandarin, e.g. 他八点就来了 "
            "vs 他八点才来?",
         zh="汉语中表示时间时“就”和“才”有什么区别？比如“他八点就来了”和“他八点才来”。",
         key="就: earlier or sooner than expected (he came already at eight), often with 了; 才: later than expected "
             "(he did not come until eight), normally without 了."),
    dict(point='reduplication',
         en="What does reduplicating a verb (e.g. 看看 kànkan, 试一试 shì yi shì) mean in Mandarin?",
         zh="汉语中动词重叠（如“看看”、“试一试”）表示什么意思？",
         key="Doing the action briefly, a little, or tentatively ('have a look', 'give it a try'); it softens requests; "
             "forms AA / A一A, and ABAB for two-syllable verbs (休息休息)."),
    dict(point='time_order',
         en="Where does a time expression such as 明天 (míngtiān, 'tomorrow') go in a Mandarin sentence? Is 我去明天北京 "
            "correct?",
         zh="汉语句子中时间词（如“明天”）应该放在什么位置？“我去明天北京”对吗？",
         key="Time expressions go before the verb, after the subject or at the start (我明天去北京 / 明天我去北京); "
             "我去明天北京 is wrong. Order: subject + time + place + verb + object."),
    dict(point='progressive',
         en="How do you express that an action is in progress (like English '-ing') in Mandarin?",
         zh="汉语中怎样表示动作正在进行？",
         key="Put 在 / 正在 / 正 before the verb, optionally 呢 at the end (他在看书呢); negated with 没(在)."),
    dict(point='yi_jiu',
         en="What does the pattern 一…就… (yī…jiù…) mean in Mandarin? Give an example.",
         zh="汉语中“一……就……”格式表示什么意思？请举例。",
         key="'As soon as A, B': the second event follows immediately (我一到家就睡觉了); also a habitual condition "
             "(他一喝酒就脸红)."),
    dict(point='lian_dou',
         en="What does the construction 连…都/也… (lián…dōu/yě…) express in Mandarin?",
         zh="汉语中“连……都/也……”格式表达什么意思？",
         key="'Even': it stresses an extreme case placed after 连 and before the verb, followed by 都/也 (他连一个字都"
             "不认识 'he doesn't even know one character'); often with negation."),
    dict(point='suiran',
         en="How is 'although' expressed in Mandarin with 虽然 (suīrán), and how does that differ from English sentence "
            "structure?",
         zh="汉语中“虽然”通常和什么词搭配使用？这和英语有什么不同？",
         key="虽然 … 但是/可是/但 …: the two connectives are normally used together (虽然很贵，但是很好), whereas English "
             "does not use 'although' and 'but' in the same sentence."),
    dict(point='duration',
         en="Where does a duration phrase like 两年 (liǎng nián, 'two years') go in a Mandarin sentence, e.g. to say "
            "'I have studied Chinese for two years'?",
         zh="表示时段的词语（如“两年”）在汉语句子中应该放在什么位置？比如要说明学习中文的时间是两年，应该怎么说？",
         key="Duration goes after the verb as a complement (我学了两年中文, or with the verb repeated: 我学中文学了两年); "
             "sentence-final 了 adds that it is still going on (我学了两年中文了). It does not go before the verb."),
]

EN_GRAMMAR = [
    dict(point='a_an', en="In English, when do you use 'a' and when 'an'?",
         key="It depends on the first sound, not the letter: 'an' before a vowel sound (an hour, an apple), 'a' before "
             "a consonant sound (a university, a car)."),
    dict(point='perfect', en="What is the difference between 'I ate' and 'I have eaten' in English?",
         key="Simple past: a finished action at a specific past time (I ate at seven). Present perfect: past action "
             "relevant now or at an unspecified time (I have already eaten); not used with a specific past time."),
    dict(point='fewer_less', en="When should you use 'fewer' and when 'less' in English?",
         key="'Fewer' with countable plural nouns (fewer books), 'less' with uncountable nouns (less water)."),
    dict(point='who_whom', en="What is the difference between 'who' and 'whom' in English?",
         key="'Who' is the subject form (Who called?), 'whom' the object form, also after prepositions (To whom did "
             "you speak?); informal English often uses 'who' for both."),
    dict(point='third_conditional', en="How is the third conditional formed in English, and what does it express?",
         key="If + past perfect, would have + past participle (If I had studied, I would have passed); an imagined "
             "result of an unreal past situation."),
    dict(point='its', en="What is the difference between 'its' and 'it's'?",
         key="'its' is the possessive (the dog wagged its tail); 'it's' is the contraction of 'it is' or 'it has'."),
    dict(point='passive', en="How do you form the passive voice in English? Give an example.",
         key="A form of 'be' + past participle; the object becomes the subject, the agent is optional with 'by' "
             "(The letter was written by Tom)."),
    dict(point='comparative', en="How are comparative and superlative adjectives formed in English?",
         key="Short adjectives take -er/-est (taller, tallest), long ones more/most (more beautiful); -y becomes -ier "
             "(happier); irregular: good/better/best, bad/worse/worst."),
    dict(point='relative', en="What is the difference between defining and non-defining relative clauses in English?",
         key="Defining clauses identify which one is meant, take no commas and allow 'that'; non-defining clauses add "
             "extra information, are set off by commas and use 'which/who', not 'that'."),
    dict(point='agreement', en="Should you say 'Everyone is here' or 'Everyone are here'? Explain the rule.",
         key="'Everyone is here': indefinite pronouns like everyone, each, somebody take a singular verb (Each of "
             "the students has a book)."),
    dict(point='gerund', en="Why do we say 'I enjoy swimming' but 'I want to swim' in English?",
         key="Some verbs are followed by a gerund (enjoy, avoid, finish), others by a to-infinitive (want, decide, "
             "hope); some take both with a change in meaning (stop, remember)."),
    dict(point='affect_effect', en="What is the difference between 'affect' and 'effect'?",
         key="'Affect' is usually a verb (to influence), 'effect' usually a noun (a result); 'to effect' means to "
             "bring about."),
    dict(point='future_continuous', en="Can the present continuous be used for the future in English? Give an example.",
         key="Yes, for fixed arrangements or plans in the near future (I'm meeting him tomorrow)."),
    dict(point='tag', en="How are tag questions formed in English, as in 'You're coming, aren't you?'",
         key="Auxiliary or modal + pronoun with the opposite polarity of the main clause (You're coming, aren't you? / "
             "She can't swim, can she?)."),
    dict(point='lay_lie', en="What is the difference between 'lay' and 'lie' in English?",
         key="'Lay' is transitive and takes an object (lay the book down; laid, laid); 'lie' is intransitive (lie "
             "down; lay, lain). The past tense of 'lie' is 'lay', which causes confusion."),
    dict(point='must_have_to', en="What is the difference between 'must' and 'have to', especially in the negative?",
         key="Both express obligation ('must' often the speaker's own, 'have to' external); 'mustn't' is a "
             "prohibition, 'don't have to' means there is no obligation."),
]


def items():
    """All Q1 items as dicts with id, point, lang ('en', 'zh' or 'en_ctrl'), question and key."""
    out = []
    for g in ZH_GRAMMAR:
        out.append(dict(id=f"zhg-{g['point']}-en", point=g['point'], lang='en', question=g['en'], key=g['key']))
        out.append(dict(id=f"zhg-{g['point']}-zh", point=g['point'], lang='zh', question=g['zh'], key=g['key']))
    for g in EN_GRAMMAR:
        out.append(dict(id=f"eng-{g['point']}", point=g['point'], lang='en_ctrl', question=g['en'], key=g['key']))
    assert len(out) == 64 and len({o['id'] for o in out}) == 64
    return out
