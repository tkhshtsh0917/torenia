"""Fictional names: the parts of entity names, towns, series and venues."""

from __future__ import annotations

FIRST = "白青朝夕霞雫柚葵椿楓澪灯汐茜藍菫鈴萩桐蓮"


SECOND = "澄浦凪瀬岬丘沢里原森谷浜野坂"


# Combinations that are well-known real places; settings must stay fictional.
REAL = {"青森", "白浜", "茜浜", "白坂", "青野", "朝里", "鈴浦", "萩原", "桐原", "桐谷", "柚原", "藍野", "椿森", "萩野"}


TOWNS = "本町 栄町 港町 緑町 旭町 錦町 若葉町 桜台 東町 西町".split()


SERIES = "ハルカゼ ミナモ ソラネ コハク ユズリハ アカツキ シズク ホタル ツキミ カザハナ".split()


VENUES = ["市民ホール", "運動公園", "国際展示場", "中央広場"]


# How a place value is written. The prefecture is fictional too and follows from the city (`prefecture`).
PLACE_FORMATS = {"city": "{prefecture}県{place}市{town}", "venue": "{place}{venue}"}
