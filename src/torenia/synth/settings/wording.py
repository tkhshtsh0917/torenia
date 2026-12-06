"""How questions are asked, other names of attributes and qualifiers, and the rates of the variations."""

from __future__ import annotations

# `--question-styles`: how the question is worded, with weights. The questions of
# first settings were all long and polite and named every attribute; people type shorter ones.
QUESTION_STYLES = [
    ("ていねいに頼む形にします（「〜を教えてください」「〜はいつですか」）。", 0.25),
    (
        "短い常体の疑問文にします。「〜は何年？」「〜は誰？」のように疑問詞で終え、「ですか」「教えてください」は付けません。",
        0.4,
    ),
    ("検索窓に打ち込むような、敬語のない短い質問にします。対象名と修飾語は省きません。", 0.25),
    ("人に尋ねる話し言葉にします（「〜っていつだっけ？」「〜ってどこにあるの？」）。", 0.1),
]


# For half of the compare settings: the attribute is asked through an adjective, as in 「どちらが深い？」.
COMPARE_STYLE = (
    "比べる属性の名前を名詞のまま置かず、「どちらが長い」「どちらの来場者が多い」のように形容詞で尋ねます。"
    "何を比べるのかは分かるように書きます。"
)


# Surface forms with the same meaning. A fact may be written with one of these instead of the name the
# question uses, so that stopping needs more than finding the question's words. They must never overlap
# a near-miss attribute or qualifier of the same domain (a near miss means something else; an alias must not).
ATTRIBUTE_ALIASES = {
    "開館日": ["オープン日"],
    "入館料": ["入場料"],
    "延床面積": ["延べ床面積", "延べ面積"],
    "年間来館者数": ["年間の来館者数", "年間入館者数"],
    "供用開始日": ["供用を開始した日"],
    "全長": ["総延長"],
    "総事業費": ["事業費の総額"],
    "一日平均の利用者数": ["1日あたりの平均利用者数"],
    "発売日": ["発売開始日", "販売開始日"],
    "希望小売価格": ["メーカー希望小売価格"],
    "重量": ["重さ"],
    "連続使用時間": ["連続駆動時間"],
    "設立日": ["設立年月日"],
    "従業員数": ["従業員の数", "社員数"],
    "資本金": ["資本金の額"],
    "本社所在地": ["本社の所在地"],
    "開催日": ["開催された日"],
    "参加者数": ["参加人数", "参加者の数"],
    "会場": ["開催場所"],
    "刊行日": ["発行日"],
    "ページ数": ["総ページ数"],
    "申請締切日": ["申請期限"],
    "上限額": ["上限金額"],
    "交付件数": ["交付した件数"],
    "高さ": ["全高"],
    "完成日": ["竣工した日"],
    "総工費": ["建設費の総額"],
    "年間来場者数": ["年間の来場者数"],
    "累計販売数": ["累計の販売数"],
    "創立日": ["創立年月日"],
    "在籍者数": ["在籍している学生の数"],
    "累計出荷台数": ["累計の出荷台数"],
    "保証期間": ["保証の期間"],
}


QUALIFIER_ALIASES = {
    "中学生以下の": ["中学生までの"],
    "開業初年度の": ["開業1年目の"],
    "2041年度の": ["2041年度における"],
    "2042年度の": ["2042年度における"],
    "税込の": ["税込みの", "消費税込みの"],
    "税抜の": ["税抜きの", "税別の"],
    "本体のみの": ["本体だけの"],
    "付属品を含む": ["付属品込みの"],
    "標準モードでの": ["標準モード時の"],
    "省電力モードでの": ["省電力モード時の"],
    "2038年3月末時点の": ["2038年3月31日時点の"],
    "2039年3月末時点の": ["2039年3月31日時点の"],
    "第5回の": ["5回目の"],
    "第6回の": ["6回目の"],
    "初版の": ["第1版の"],
    "個人向けの": ["個人を対象とした"],
    "団体向けの": ["団体を対象とした"],
    "建設当初の": ["完成当時の"],
    "改修後の": ["改修工事後の"],
    "計画時の": ["計画段階での"],
    "公開初年度の": ["公開1年目の"],
    "2043年度の": ["2043年度における"],
    "国内での": ["日本国内での"],
    "海外での": ["国外での"],
    "全世界での": ["世界全体での"],
    "発売当初の": ["発売時点の"],
    "創立当初の": ["開校当初の"],
    "移転後の": ["移転したあとの"],
    "キャンパス全体の": ["全キャンパスの"],
    "本館の": ["本館だけの"],
    "初代モデルの": ["初代機の"],
    "2代目モデルの": ["2代目機の"],
    "発売時の": ["発売当時の"],
    "国内の": ["日本国内の"],
    "全世界の": ["世界全体の"],
}


ALIAS_RATE = 0.5


# Per requirement with a qualifier axis: a near miss that gives the value without the qualifier
# (「入館料は900円」 for 高校生の入館料). Which category it belongs to is unknown, so it does not answer.
DROP_RATE = 0.5


# Per conflicted requirement: a snippet that states the support value and that the conflict value was
# corrected to it. Seeing it settles the conflict; inferring from dates or authority does not count.
CORRECTION_RATE = 0.5


# Share of snippets that name their entity only in the title and refer to it as 同館, 同社 ... in the text.
TITLE_ONLY_RATE = 0.2


REFERENCE = {
    "施設": "同館",
    "交通": "同路線",
    "製品": "同製品",
    "組織": "同社",
    "イベント": "同大会",
    "出版": "同書",
    "制度": "同制度",
    "建造物": "同施設",
    "商品": "同商品",
    "教育機関": "同校",
    "製品系列": "同シリーズ",
}


KINDS = (("single", 0.3), ("multi", 0.45), ("compare", 0.25))


# The word a comparison fact is written with: 「AはBを上回る」. It stands where other facts have a value.
EXCEEDS = "上回"
