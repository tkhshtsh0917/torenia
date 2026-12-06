"""Attributes whose value is a person, related entities and the relations between entities."""

from __future__ import annotations

from .domains import COMPANY
from .shapes import Attribute, Relation

# `--people`: one attribute per domain whose value is a person, so that some questions
# ask 誰. Kept out of DOMAINS, so the settings without the option are drawn as before.
# fmt: off
PEOPLE: dict[str, Attribute] = {
    "施設": ("初代館長", "text", "person", None, ["設計者", "名誉館長"]),
    "交通": ("設計責任者", "text", "person", None, ["施工責任者", "初代所長"]),
    "製品": ("開発責任者", "text", "person", None, ["デザイン担当者", "広報担当者"]),
    "組織": ("創業者", "text", "person", None, ["初代会長", "現在の代表者"]),
    "イベント": ("実行委員長", "text", "person", ["第5回の", "第6回の"], ["総合司会", "大会顧問"]),
    "出版": ("編集責任者", "text", "person", ["初版の", "改訂版の"], ["監修者", "装丁の担当者"]),
    "建造物": ("設計者", "text", "person", None, ["施工責任者", "初代管理者"]),
    "商品": ("考案者", "text", "person", None, ["販売責任者", "パッケージのデザイン担当者"]),
    "教育機関": ("創立者", "text", "person", None, ["初代校長", "初代理事長"]),
    "製品系列": ("開発責任者", "text", "person", ["初代モデルの", "2代目モデルの"], ["デザイン担当者", "広報担当者"]),
}


# fmt: on
# A person is a fictional family name (made like a place name) and one of these given names.
GIVEN = "恒一 千鶴 朔太郎 美緒 航 志保 礼二 澄江 遥 修平 文乃 啓介".split()


# `--near-misses`: an entity that belongs with the asked one and is not it. On real
# search the model took the first model of a series for the maker's first product. `{key}` is the asked name.
RELATED: dict[str, list[str]] = {
    "施設": ["{key}別館", "{key}分館"],
    "交通": ["第二{key}", "旧{key}"],
    "製品": ["{key}ミニ", "{key}プラス"],
    "組織": ["{key}グループ", "{key}サービス"],
    "イベント": ["{key}前夜祭", "{key}ジュニア大会"],
    "出版": ["{key}別冊", "{key}資料編"],
    "建造物": ["第二{key}", "旧{key}"],
    "商品": ["{key}ミニ", "{key}プレミアム"],
    "教育機関": ["{key}附属中学校", "{key}分校"],
    "製品系列": ["{key}ミニ", "{key}プロ"],
}


# Bridge questions, per domain. A target type of None means any type of the target domain.
# fmt: off
RELATIONS: dict[str, list[Relation]] = {
    "施設": [("運営元", "組織", "{a}の運営元", None, ["設計会社", "施工会社"]),
             ("設計会社", "組織", "{a}を設計した会社", COMPANY, ["施工会社", "運営元"])],
    "交通": [("施工会社", "組織", "{a}を施工した会社", COMPANY, ["設計会社", "運営元"]),
             ("運営元", "組織", "{a}の運営元", COMPANY, ["施工会社", "設計会社"])],
    "製品": [("製造元", "組織", "{a}の製造元", COMPANY, ["販売代理店"])],
    "組織": [("主力製品", "製品", "{a}の主力製品", None, ["最初の製品", "最新の製品"])],
    "イベント": [("主催者", "組織", "{a}の主催者", None, ["協賛企業", "運営委託先"])],
    "出版": [("発行元", "組織", "{a}の発行元", None, ["印刷会社", "編集協力団体"])],
    "制度": [("運営元", "組織", "{a}の運営元", ["文化財団"], ["申請窓口の委託先"])],
    "建造物": [("設計会社", "組織", "{a}を設計した会社", COMPANY, ["施工会社", "管理団体"]),
               ("管理団体", "組織", "{a}の管理団体", None, ["設計会社", "所有者"])],
    "商品": [("製造元", "組織", "{a}の製造元", COMPANY, ["販売元", "企画会社"])],
    "教育機関": [("設置者", "組織", "{a}の設置者", ["文化財団"], ["後援団体", "同窓会"])],
    "製品系列": [("開発元", "組織", "{a}を開発した会社", COMPANY, ["販売元", "製造委託先"])],
}
