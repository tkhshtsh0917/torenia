"""Where a snippet appears: site names and hosts, writing styles, and article boilerplate."""

from __future__ import annotations

from .names import FIRST, SECOND

# The source of a snippet written as a host name, the way real search results show
# it. One pattern per entry of SITES, in the same order; `{r}` is the reading of the place. The names end
# in .example, which is reserved (RFC 2606), so none can be a real site.
HOSTS = [
    "www.city.{r}.example",
    "www.{r}-shimbun.example",
    "{r}-times.example",
    "machiaruki-{r}.example",
    "{r}-kanko.example",
    "qa.kurashi-hiroba.example",
    "gadget-kenbun.example",
    "{r}-keizai.example",
    "portal.{r}.example",
    "weekly-{r}.example",
]


READINGS = dict(
    zip(
        FIRST + SECOND,
        "shiro ao asa yu kasumi shizuku yuzu aoi tsubaki kaede mio akari shio akane ai sumire suzu hagi kiri hasu "
        "sumi ura nagi se misaki oka sawa sato hara mori tani hama no saka".split(),
        strict=True,
    )
)


# Lines of a web page (torenia.synth.shape) that say nothing about any entity. Real search
# results carry such lines between the sentences that matter.
BOILERPLATE = [
    "目次",
    "関連記事",
    "続きを読む",
    "この記事をシェアする",
    "コメントを書く",
    "ホーム > 記事一覧",
    "[編集]",
    "画像を拡大する",
    "前の記事へ",
    "次の記事へ",
    "お問い合わせ",
    "プライバシーポリシー",
]


# The host of a snippet shaped like an encyclopedia article (reserved name, as in HOSTS).
ENCYCLOPEDIA_HOST = "ja.hyakka-jiten.example"


STYLES = [
    "公式サイトのお知らせ",
    "ニュース記事",
    "個人ブログ",
    "Q&Aサイトの回答",
    "一覧・まとめページ",
    "広報誌の記事",
    "SNSの投稿",
]


SITES = [
    "{p}市公式サイト",
    "{p}新聞デジタル",
    "{p}タイムズ",
    "まちあるき{p}",
    "{p}観光ナビ",
    "暮らしのQ&A広場",
    "ガジェット見聞帖",
    "{p}経済新聞",
    "地域情報ポータル{p}",
    "週刊{p}",
]


# Long articles (document settings): the style of the whole article.
ARTICLE_STYLES = [
    "公式サイトの紹介ページ",
    "長めのニュース記事",
    "広報誌の特集記事",
    "解説ブログの記事",
    "事典ふうの解説",
]


# Decoy dates that happen before the event they refer to (an announcement precedes a release), or after it.
BEFORE = {
    "着工日",
    "竣工日",
    "発表日",
    "予約開始日",
    "申込締切日",
    "開催発表日",
    "編集完了日",
    "完成式の日",
    "創業日",
    "条例の公布日",
    "申請開始日",
    "設置認可の日",
}


AFTER = {
    "事業開始日",
    "出荷開始日",
    "登記完了の公告日",
    "受付開始日",
    "交付決定日",
    "一般公開の開始日",
    "販売終了日",
    "生産終了日",
}
