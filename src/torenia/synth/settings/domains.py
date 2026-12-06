"""The domains: their entity types, attributes, value ranges and relations."""

from __future__ import annotations

from .shapes import DomainSpec

# fmt: off
DOMAINS: dict[str, DomainSpec] = {
    "施設": DomainSpec(types="資料館 図書館 水族館 美術館 展望台 体育館".split(), attrs=[
        ("開館日", "date", None, None, ["開館予定日", "着工日", "竣工日"]),
        ("入館料", "number", ("円", 200, 2000, 10), ["大人の", "高校生の", "中学生以下の", "シニアの"], ["駐車料金", "年間パスポートの料金"]),
        ("延床面積", "number", ("平方メートル", 800, 30000, 10), None, ["敷地面積", "展示室の面積"]),
        ("年間来館者数", "number", ("人", 5000, 900000, 100), ["開館初年度の", "2041年度の"], ["来館者の目標数"]),
    ]),
    "交通": DomainSpec(types="大橋 トンネル 新線 ロープウェイ 航路".split(), attrs=[
        ("供用開始日", "date", None, None, ["着工日", "開通予定日", "完成式の日"]),
        ("全長", "number", ("メートル", 120, 9000, 1), None, ["主径間長", "接続道路の長さ"]),
        ("総事業費", "number", ("億円", 12, 2400, 1), ["当初計画の", "最終的な"], ["年間維持費"]),
        ("一日平均の利用者数", "number", ("人", 800, 90000, 10), ["開業初年度の", "2042年度の"], ["計画時の想定利用者数"]),
    ]),
    "製品": DomainSpec(types="電動自転車 ノートパソコン 炊飯器 腕時計型端末 ロボット掃除機".split(), attrs=[
        ("発売日", "date", None, None, ["発表日", "予約開始日", "出荷開始日"]),
        ("希望小売価格", "number", ("円", 4800, 480000, 100), ["税込の", "税抜の"], ["下取り価格"]),
        # 梱包時の重量 was read as the product weight by both verifiers; no attribute decoy for 重量.
        ("重量", "number", ("グラム", 90, 24000, 10), ["本体のみの", "付属品を含む"], []),
        ("連続使用時間", "number", ("時間", 3, 90, 1), ["標準モードでの", "省電力モードでの"], ["充電時間"]),
    ]),
    "組織": DomainSpec(types="技研 物産 精工 製作所 文化財団".split(), attrs=[
        # 創業日 is read as the founding date by both verifiers, so it is not a usable decoy for 設立日.
        ("設立日", "date", None, None, ["事業開始日", "登記完了の公告日"]),
        ("従業員数", "number", ("人", 12, 9000, 1), ["2038年3月末時点の", "2039年3月末時点の"], ["役員数"]),
        ("資本金", "number", ("万円", 1000, 90000, 100), None, ["売上高", "純利益"]),
        ("本社所在地", "text", "city", None, ["工場の所在地", "研究所の所在地"]),
    ]),
    "イベント": DomainSpec(types="音楽祭 花火大会 市民マラソン 映画祭 見本市".split(), attrs=[
        ("開催日", "date", None, ["第5回の", "第6回の"], ["申込締切日", "開催発表日"]),
        # 定員 invited 「定員が埋まった」, which states the participant count; dropped as a decoy.
        ("参加者数", "number", ("人", 300, 60000, 10), ["第5回の", "第6回の"], ["申込者数"]),
        ("会場", "text", "venue", ["第5回の", "第6回の"], ["受付会場", "前夜祭の会場"]),
    ]),
    "出版": DomainSpec(types="町史 年報 記念誌 研究紀要".split(), attrs=[
        ("刊行日", "date", None, ["初版の", "改訂版の"], ["予約開始日", "編集完了日"]),
        ("ページ数", "number", ("ページ", 48, 960, 4), ["初版の", "改訂版の"], ["付録のページ数"]),
        ("定価", "number", ("円", 800, 12000, 100), ["初版の", "改訂版の"], ["予約特価"]),
    ]),
    # The dev-only domain. Not in CLASSIC: name it with --domains.
    "制度": DomainSpec(types="創業支援補助金 子育て応援助成金 省エネ改修補助金 文化活動助成金 給付型奨学金".split(), attrs=[
        ("創設日", "date", None, None, ["条例の公布日", "受付開始日"]),
        ("申請締切日", "date", None, ["2044年度の", "2045年度の"], ["申請開始日", "交付決定日"]),
        ("上限額", "number", ("万円", 5, 500, 5), ["個人向けの", "団体向けの"], ["予算総額"]),
        ("交付件数", "number", ("件", 10, 900, 1), ["2043年度の", "2044年度の"], ["申請件数"]),
    ]),
    # Added after CLASSIC. Their qualifiers are the conditions that real search results often leave out:
    # the original state against a later one, the home market against abroad, the whole against a part,
    # a plan against what happened, the first generation against the next. Not in CLASSIC.
    "建造物": DomainSpec(types="電波塔 展望タワー 吊り橋 ダム 灯台".split(), attrs=[
        ("高さ", "number", ("メートル", 30, 400, 1), ["建設当初の", "改修後の"], ["展望室の高さ", "海抜"]),
        ("完成日", "date", None, None, ["着工日", "完成予定日", "一般公開の開始日"]),
        ("総工費", "number", ("億円", 5, 900, 1), ["計画時の", "最終的な"], ["年間維持費"]),
        ("年間来場者数", "number", ("人", 10000, 2000000, 1000), ["公開初年度の", "2043年度の"], ["来場者の目標数"]),
    ]),
    "商品": DomainSpec(types="菓子 清涼飲料 即席麺 洗剤 文具".split(), attrs=[
        ("発売日", "date", None, ["国内での", "海外での"], ["発表日", "販売終了日"]),
        ("累計販売数", "number", ("万個", 10, 90000, 10), ["国内での", "全世界での"], ["年間の販売目標"]),
        ("希望小売価格", "number", ("円", 80, 3000, 10), ["発売当初の", "2041年の改定後の"], ["業務用の価格"]),
        ("内容量", "number", ("グラム", 20, 2000, 5), ["通常品の", "大容量品の"], []),
    ]),
    "教育機関": DomainSpec(types="高等学校 大学 専門学校 高等専門学校 短期大学".split(), attrs=[
        ("創立日", "date", None, None, ["設置認可の日", "新校舎の落成日"]),
        ("校舎の所在地", "text", "city", ["創立当初の", "移転後の"], ["附属施設の所在地", "運動場の所在地"]),
        ("在籍者数", "number", ("人", 80, 30000, 10), ["創立時の", "2042年度の"], ["入学定員"]),
        ("延床面積", "number", ("平方メートル", 2000, 200000, 10), ["キャンパス全体の", "本館の"], ["敷地面積"]),
    ]),
    "製品系列": DomainSpec(types="携帯ゲーム機 デジタルカメラ ワイヤレスイヤホン 電子辞書 家庭用プリンター".split(), attrs=[
        ("発売日", "date", None, ["初代モデルの", "2代目モデルの"], ["発表日", "生産終了日"]),
        ("本体価格", "number", ("円", 4800, 198000, 100), ["発売時の", "値下げ後の"], ["下取り価格"]),
        ("累計出荷台数", "number", ("万台", 1, 9000, 1), ["国内の", "全世界の"], ["年間の生産能力"]),
        ("保証期間", "number", ("か月", 6, 120, 6), ["本体の", "バッテリーの"], []),
    ]),
}


# Domains drawn by default. A domain added later must be named with --domains, so that settings made
# from earlier seeds do not change.
CLASSIC = ("施設", "交通", "製品", "組織", "イベント", "出版")


COMPANY = ["技研", "物産", "精工", "製作所"]
