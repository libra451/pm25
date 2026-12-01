# fetch_official.py
# 에어코리아 공식 초미세먼지 예보(전북 지역 등급)를 날짜별로 받아 저장한다. 우리 모델과 비교용.
#
#   python fetch_official.py            (최근 90일)
#   python fetch_official.py 120        (최근 120일)
#
# 받는 것 (같은 API 키 AIRKOREA_KEY 사용)
#   1) 대기질 예보통보: 발표일마다 오늘/내일/모레 등급 (좋음·보통·나쁨·매우나쁨)
#   2) 초미세먼지 주간예보: 발표일마다 이후 4일의 고농도 여부 (낮음·높음)
# 결과: data/raw/official_daily.csv, data/raw/official_week.csv, 원본 응답 data/raw/official_raw.jsonl

import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

from airkorea_api import get_key

BASE = "http://apis.data.go.kr/B552584/ArpltnInforInqireSvc/"
REGION = "전북"
DAYS = int(sys.argv[1]) if len(sys.argv) > 1 else 90
OUT = Path("data/raw")
OUT.mkdir(parents=True, exist_ok=True)
key = get_key()


def call(op, params):
    p = {"serviceKey": key, "returnType": "json", "numOfRows": 100, "pageNo": 1, **params}
    for attempt in range(3):
        try:
            r = requests.get(BASE + op, params=p, timeout=30)
            return r.json()["response"]["body"].get("items") or []
        except Exception as e:
            err = e
            time.sleep(2)
    print(f"  ! {op} {params}: {err} / {getattr(r, 'text', '')[:150]}")
    return None


def region_grade(text):
    """'서울 : 보통,제주 : 좋음,전북 : 나쁨' → '나쁨'"""
    for part in str(text).split(","):
        if ":" in part:
            name, g = part.split(":", 1)
            if name.strip() == REGION:
                return g.strip()
    return None


daily, week, fail = [], [], 0
raw_f = open(OUT / "official_raw.jsonl", "w", encoding="utf-8")
for i in range(DAYS, -1, -1):
    d = (date.today() - timedelta(days=i)).isoformat()
    items = call("getMinuDustFrcstDspth", {"searchDate": d, "InformCode": "PM25"})
    if items is None:
        fail += 1
    else:
        for it in items:
            raw_f.write(json.dumps({"op": "daily", "searchDate": d, **it}, ensure_ascii=False) + "\n")
            if it.get("informCode") not in (None, "PM25"):
                continue
            daily.append({"issued": it.get("dataTime"), "target": it.get("informData"),
                          "grade": region_grade(it.get("informGrade"))})
    w = call("getMinuDustWeekFrcstDspth", {"searchDate": d})
    if w:
        for it in w:
            raw_f.write(json.dumps({"op": "week", "searchDate": d, **it}, ensure_ascii=False) + "\n")
            for n, key_ in enumerate(["One", "Two", "Three", "Four"], start=1):
                week.append({"issued": it.get("presnatnDt") or d, "target": it.get(f"frcst{key_}Dt"),
                             "grade": region_grade(it.get(f"frcst{key_}Cn"))})
    print(f"{d}  일예보 {len(items) if items else 0}건  주간 {len(w) if w else 0}건")
    time.sleep(0.3)
raw_f.close()

pd.DataFrame(daily).drop_duplicates().to_csv(OUT / "official_daily.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(week).drop_duplicates().to_csv(OUT / "official_week.csv", index=False, encoding="utf-8-sig")
print(f"\n저장: official_daily.csv {len(daily)}행, official_week.csv {len(week)}행 (실패 {fail}일)")
print("완료. Claude에게 알려 주세요.")
