#!/usr/bin/env python3
"""
generate_dataset.py  --  RL Exam Seating & Invigilation Scheduling: dataset builder
------------------------------------------------------------------------------
Input  : the REAL data transcribed from the university PDF
         ("CSAI Midterm Exams Fall 2026 - Protecting Schedule", 7-14 Nov 2026).
Output : CSV tables + one Excel workbook.  Every row carries a `source` tag:
         REAL      = copied from the university PDF
         DERIVED   = computed from REAL data (no randomness)
         ASSUMED   = a documented assumption (replace when the real value arrives)
         SYNTHETIC = randomly generated (seeded) to fill a missing table
Run    : python generate_dataset.py [output_dir]      (seed fixed -> reproducible)
"""
import os, re, sys, math, zipfile, shutil
from collections import defaultdict
import numpy as np
import pandas as pd
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

SEED = 42
OUTDIR = sys.argv[1] if len(sys.argv) > 1 else "/mnt/user-data/outputs"
rng = np.random.default_rng(SEED)

# ----------------------------------------------------------------- REAL DATA --
SLOTS = {"S1": ("08:30", "09:30"), "S2": ("09:45", "10:45"), "S3": ("11:00", "12:00"),
         "S4": ("12:15", "13:15"), "S5": ("13:30", "14:30"), "S6": ("14:45", "15:45"),
         "S7": ("16:00", "17:00")}
WEEKDAY = {"2026-11-07": "Sat", "2026-11-08": "Sun", "2026-11-09": "Mon", "2026-11-10": "Tue",
           "2026-11-11": "Wed", "2026-11-12": "Thu", "2026-11-14": "Sat"}
# page headers in the PDF: (rooms, students)
PDF_HEADERS = {"2026-11-07": (7, 469), "2026-11-08": (13, 1319), "2026-11-09": (5, 241),
               "2026-11-10": (3, 39), "2026-11-11": (8, 1013), "2026-11-12": (7, 663),
               "2026-11-14": (6, 1205)}

# date|slot|hall|course|students|protectors|supervisors
GRID = """
2026-11-07|S3|G007-C|DSAI 427|17|P39|
2026-11-07|S3|G008-C|CSAI 100|14|P38|
2026-11-07|S4|G008-B|SW 401|30|P01,P04|
2026-11-07|S6|G006-B|DSAI 203|150|P01,P02,P05,P06,P14,P16,P18,P24|P10,P39
2026-11-07|S6|G011-B|DSAI 203|150|P04,P08,P11,P22,P25,P29,P35,P40|P37,P38
2026-11-07|S6|G035-B|DSAI 203|39|P21,P27|
2026-11-07|S6|G008-C|ITNS 404|11|P23|
2026-11-07|S7|G005-C|DSAI 413|31|P05,P24|
2026-11-07|S7|G007-C|IT 205|27|P10|
2026-11-08|S1|G009-B|DSAI 353|30|P21,P39|
2026-11-08|S3|F014-E|SWGCG 401|7|P10|
2026-11-08|S3|S006-F|CSAI 301|170|P01,P08,P09,P22,P24,P26,P29,P33,P38|P27,P34
2026-11-08|S5|F015-D|CSAI 202|49|P09,P18|
2026-11-08|S5|F012-E|SWHCI 301|3|P28|
2026-11-08|S5|F013-E|CSAI 202|24|P19,P22|
2026-11-08|S5|F005-F|CSAI 202|297|P04,P06,P16,P21,P23,P26,P31,P32,P36,P39|P40
2026-11-08|S5|G006-B|CSAI 101/111|134|P01,P02,P20,P27,P34|
2026-11-08|S5|G011-B|CSAI 101/111|134|P05,P15,P17,P30,P38|
2026-11-08|S5|G019-B|CSAI 101/111|134|P03,P10,P12,P13,P24|
2026-11-08|S5|G025-B|CSAI 101/111|138|P07,P14,P29,P33,P35|P37
2026-11-08|S5|G033-B|CSAI 202|84|P08,P11,P25|
2026-11-08|S6|G011-B|CSAI 302|49|P13,P20,P39|
2026-11-08|S6|G008-C|DSAI 406|14|P12|
2026-11-08|S7|F015-D|SWAPD 301|44|P02,P06|
2026-11-08|S7|F014-E|SWHCI 352|8|P20|
2026-11-09|S1|G025-B|DSAI 402|96|P11,P25,P28,P32,P37|P30
2026-11-09|S1|G007-C|IT 411|11|P23|
2026-11-09|S2|G011-B|DSAI 308|87|P28,P30,P32,P37|P25
2026-11-09|S3|G005-C|CSAI 253|34|P28,P32|
2026-11-09|S6|F012-E|ITNS 301|3|P32|
2026-11-09|S6|G007-C|SWGCG 301|10|P11|
2026-11-10|S3|F012-E|SWHCI 401|2|P36|
2026-11-10|S3|G008-C|SW 403|8|P35|
2026-11-10|S5|F012-E|IT 402|6|P36|
2026-11-10|S6|G007-C|SWAPD 451|19|P35|
2026-11-10|S7|G008-C|IT 308|4|P36|
2026-11-11|S1|G006-B|CSAI 252|131|P01,P03,P05,P12,P15,P22,P40|P19,P20
2026-11-11|S1|G011-B|CSAI 252|131|P13,P14,P24,P27,P32,P34,P37|P02,P18
2026-11-11|S1|G019-B|CSAI 252|131|P06,P07,P16,P21,P25,P29,P35|P30,P31
2026-11-11|S1|G025-B|CSAI 252|135|P04,P09,P10,P17,P26,P36,P38|P11,P39
2026-11-11|S1|G007-C|ITNS 403|11|P33|
2026-11-11|S3|G006-B|DSAI 403|91|P02,P09,P15,P19,P29|P01
2026-11-11|S3|G011-B|SW 252|66|P05,P06,P17|
2026-11-11|S5|F012-E|SWAPD 402|22|P02|
2026-11-11|S5|G004-C|DSAI 104|26|P12|
2026-11-11|S7|F005-F|CSAI 203|269|P04,P06,P07,P11,P14,P16,P17,P18,P25,P27,P29,P30,P40|P03,P13,P15,P19,P24,P36
2026-11-12|S1|G008-C|SWGCG 402|6|P33|
2026-11-12|S2|G019-B|SW 301|65|P19,P20,P40|P08
2026-11-12|S4|G006-B|DSAI 456|96|P07,P17,P23,P26,P33|P20
2026-11-12|S5|G006-B|CSAI 201|144|P08,P10,P12,P13,P18,P22,P31|P16,P28
2026-11-12|S5|G008-B|CSAI 201|28|P23,P27|
2026-11-12|S5|G011-B|CSAI 201|143|P03,P05,P09,P17,P21,P30,P38|P29,P40
2026-11-12|S5|G019-B|CSAI 201|143|P07,P14,P15,P19,P20,P26,P34|P33,P36
2026-11-12|S7|F013-E|SWHCI 402|2|P31|
2026-11-12|S7|G036-B|CSAI 251|36|P13,P33|
2026-11-14|S1|G006-B|CSAI 205|122|P04,P09,P16,P21,P30,P31|P05,P35
2026-11-14|S1|G011-B|CSAI 205|122|P01,P08,P15,P18,P34,P39|P13,P25
2026-11-14|S1|G019-B|CSAI 205|122|P03,P10,P12,P14,P19,P38|P17,P22
2026-11-14|S1|G008-C|SWAPD 401|25|P23|
2026-11-14|S3|G006-B|CSAI 102/112|132|P03,P08,P16,P22,P27,P34,P38|P07,P17
2026-11-14|S3|G011-B|CSAI 102/112|131|P01,P02,P05,P11,P30,P37,P39|P04,P21
2026-11-14|S3|G019-B|CSAI 102/112|131|P13,P14,P20,P23,P24,P25|P09,P32
2026-11-14|S3|G025-B|CSAI 102/112|136|P15,P19,P28,P33,P35,P36|P06,P26
2026-11-14|S3|G033-B|SW 402|89|P10,P18,P31,P40|P12
2026-11-14|S6|G025-B|DSAI 307|117|P03,P26,P28,P34,P35,P40|P23
2026-11-14|S6|G008-C|ITNS 406|10|P06|
2026-11-14|S7|G006-B|SW 302|68|P07,P31,P37|P14
"""
# GER exams: appear ONLY in the invigilator pages (no student count / instructor in the PDF)
GER = [("2026-11-08", "S2", "F005-F", "SCH 244 / SCH 281", "P02"),
       ("2026-11-08", "S3", "F005-F", "SCH 210", "P03,P04"),
       ("2026-11-10", "S6", "F005-F", "SCH 211", "P07,P08"),
       ("2026-11-11", "S4", "F005-F", "SCH 261", "P09,P12"),
       ("2026-11-11", "S2", "G006-B", "SCH 105 / SCH 105 (BUS)", "P15")]

COURSES = {  # code: (title, instructors)
 "DSAI 427": ("Big Data Analytics", "Mayada Ali"),
 "CSAI 100": ("Intro to Computational Science and AI", "Khaled El Sayed"),
 "SW 401": ("Parallel and Distributed Computing", "Samar Elbedwehy"),
 "DSAI 203": ("Data Integration and Visualization", "Mohamed Elhalaby, Saeed Mohsen"),
 "ITNS 404": ("Net Performance Monitoring & Troubleshooting", "Mohamed Mahdy"),
 "DSAI 413": ("Multimedia Analytics", "Saeed Mohsen"),
 "IT 205": ("Enterprise System Architecture", "Mohamed Mahdy"),
 "DSAI 353": ("Natural Language Processing", "Samar Elbedwehy"),
 "SWGCG 401": ("Design & Geom Modeling for Vis & Comm", "Mahmoud Zeidan"),
 "CSAI 301": ("Artificial Intelligence", "Sabah Sayed"),
 "CSAI 202": ("Introduction to Database Systems", "Ashraf Hendam, Yousry Abdelazeem"),
 "SWHCI 301": ("Prototyping Algorithmic Experiences", "Hussein Jad"),
 "CSAI 101/111": ("Fundamentals of Programming", "Ghada Dahy, Ibrahim Eldesouky"),
 "CSAI 302": ("Advanced Database Systems", "Yousry Abdelazeem"),
 "DSAI 406": ("Machine Learning Eng for Production", "Saeed Mohsen"),
 "SWAPD 301": ("Software Systems Requirements Dev", "Dina Ezzat"),
 "SWHCI 352": ("User-Focused Sensing Systems", "Hussein Jad"),
 "DSAI 402": ("Reinforcement Learning", "Mohamed Ghalwash"),
 "IT 411": ("Enterprise Resources Planning", "Sahar Abdelrahman"),
 "DSAI 308": ("Deep Learning", "Khaled El Sayed"),
 "CSAI 253": ("Machine Learning", "Khaled El Sayed"),
 "ITNS 301": ("Network Administration", "Tarek Salem"),
 "SWGCG 301": ("Computer Graphics and Multimedia Systems", "Yahia El-Wahed"),
 "SWHCI 401": ("Human Information Processing and AI", "Sherif ElGohary"),
 "SW 403": ("AI in Modern Software Engineering", "Mohamed Rakha"),
 "IT 402": ("Fundamentals of Cybersecurity & Encryption", "Sahar Abdelrahman"),
 "SWAPD 451": ("Software Maintenance", "Mohamed Rakha"),
 "IT 308": ("Cloud Computing Architecture", "Sahar Abdelrahman"),
 "CSAI 252": ("Introduction to Computer Networks", "Heba Aty, Tarek Salem"),
 "ITNS 403": ("Storage Area Networks", "Tarek Salem"),
 "DSAI 403": ("Nature Inspired Computation", "Mohamed Ata"),
 "SW 252": ("Embedded Systems", "Manar Shaker"),
 "SWAPD 402": ("Mobile Application Development", "Yousry Abdelazeem"),
 "DSAI 104": ("Knowledge Representation and Reasoning", "Saeed Mohsen"),
 "CSAI 203": ("Introduction to Software Engineering", "Mahmoud Zeidan, Mohamed Rakha, Sabah Sayed"),
 "SWGCG 402": ("Visual Effects Production", "Hussein Jad"),
 "SW 301": ("Object-Oriented Analysis and Design", "Mahmoud Zeidan"),
 "DSAI 456": ("Speech Recognition", "Mohamed Ghalwash"),
 "CSAI 201": ("Data Structures", "Elmahdy Maree, Mayada Ali, Mohamed Elhalaby"),
 "SWHCI 402": ("AI Based Products and Services", "Hussein Jad"),
 "CSAI 251": ("Algorithm Design and Analysis", "Mayada Ali"),
 "CSAI 205": ("Fundamentals of Circuits and Electronics", "Mohamed Ata"),
 "SWAPD 401": ("Software Testing, Validation, and QA", "Amr Afifi"),
 "CSAI 102/112": ("Digital Logic and Computer Architecture", "Elmahdy Maree, Ibrahim Swelam, Mohamed Ghalwash"),
 "SW 402": ("Software Project Management", "Amr Afifi"),
 "DSAI 307": ("Statistical Inference", "Rasha Mandouh"),
 "ITNS 406": ("Network Resilience and Hardening", "Mohamed Mahdy"),
 "SW 302": ("User Interface Development", "Mohamed Rakha"),
 "SCH 244 / SCH 281": ("Leadership & Professionalism (GER)", ""),
 "SCH 210": ("Social Issues (GER)", ""),
 "SCH 211": ("Professional Ethics and Legal Aspects (GER)", ""),
 "SCH 261": ("Engineering Project Management (GER)", ""),
 "SCH 105 / SCH 105 (BUS)": ("Critical Thinking (GER)", ""),
}
# per-person totals read from the 40 invigilator pages: person:(total duties, supervisor duties)
EXPECTED = {}
for tok in ("P01:8:1 P02:8:1 P03:8:1 P04:8:1 P05:8:1 P06:8:1 P07:8:1 P08:8:1 P09:8:1 P10:8:1 "
            "P11:7:1 P12:8:1 P13:8:2 P14:8:1 P15:8:1 P16:7:1 P17:8:2 P18:7:1 P19:8:2 P20:8:2 "
            "P21:7:1 P22:7:1 P23:8:1 P24:7:1 P25:8:2 P26:7:1 P27:7:1 P28:7:1 P29:7:1 P30:8:2 "
            "P31:7:1 P32:7:1 P33:8:1 P34:7:1 P35:8:1 P36:8:2 P37:7:2 P38:8:1 P39:8:2 P40:8:2").split():
    p, t, s = tok.split(":"); EXPECTED[p] = (int(t), int(s))

# ------------------------------------------------------------- BUILD REAL ----
rows = []
for line in GRID.strip().splitlines():
    d, sl, hall, course, n, prot, sup = line.split("|")
    rows.append(dict(date=d, slot_id=sl, hall_id=hall, course_code=course, students_seated=int(n),
                     prot=[x for x in prot.split(",") if x], sup=[x for x in sup.split(",") if x], is_ger=False))
for d, sl, hall, course, prot in GER:
    rows.append(dict(date=d, slot_id=sl, hall_id=hall, course_code=course, students_seated=np.nan,
                     prot=prot.split(","), sup=[], is_ger=True))
rows.sort(key=lambda r: (r["date"], r["slot_id"], r["hall_id"]))
for i, r in enumerate(rows, 1):
    r["exam_id"] = f"E{i:03d}"
    r["ts_id"] = f"{r['date']}_{r['slot_id']}"

exam_recs, asg = [], []
for r in rows:
    npr, nsu = len(r["prot"]), len(r["sup"])
    n = r["students_seated"]
    rmin = None if r["is_ger"] else math.ceil(n / 30)
    rmax = None if r["is_ger"] else max(rmin, math.floor(n / 25))
    rule = {"rule_min_per_30": rmin, "rule_max_per_25": rmax}
    for k, cnt in (("A", npr + nsu), ("B", nsu), ("C", npr)):   # A=all invigilators, B=SUPERVISOR role only, C=PROTECTOR only
        rule[f"rule{k}_min_ok"] = None if r["is_ger"] else bool(cnt >= rmin)
        rule[f"rule{k}_band_ok"] = None if r["is_ger"] else bool(rmin <= cnt <= rmax)
    exam_recs.append(dict(
        exam_id=r["exam_id"], course_code=r["course_code"], course_title=COURSES[r["course_code"]][0],
        instructors=COURSES[r["course_code"]][1], date=r["date"], weekday=WEEKDAY[r["date"]],
        slot_id=r["slot_id"], ts_id=r["ts_id"], start=SLOTS[r["slot_id"]][0], end=SLOTS[r["slot_id"]][1],
        hall_id=r["hall_id"], students_seated=n, n_protectors=npr, n_supervisors=nsu,
        n_invigilators=npr + nsu,
        students_per_protector=None if r["is_ger"] else round(n / npr, 2),
        exam_type="INVIGILATION_ONLY_GER" if r["is_ger"] else "STUDENT_SEATING",
        required_invigilators=(npr + nsu) if r["is_ger"] else rmin,
        baseline_minus_required=0 if r["is_ger"] else (npr + nsu - rmin),
        needs_student_assignment=not r["is_ger"], **rule,
        is_ger=r["is_ger"],
        source="REAL (invigilator pages only; no student count)" if r["is_ger"] else "REAL"))
    for p in r["prot"]:
        asg.append(dict(exam_id=r["exam_id"], person_id=p, role="PROTECTOR_GER" if r["is_ger"] else "PROTECTOR",
                        ts_id=r["ts_id"], source="REAL"))
    for p in r["sup"]:
        asg.append(dict(exam_id=r["exam_id"], person_id=p, role="SUPERVISOR", ts_id=r["ts_id"], source="REAL"))
exams = pd.DataFrame(exam_recs)
assign = pd.DataFrame(asg); assign.insert(0, "assignment_id", [f"A{i:04d}" for i in range(1, len(assign) + 1)])
assign = assign.drop(columns="ts_id")
exam_ts = exams.set_index("exam_id")["ts_id"]
assign["ts_id"] = assign["exam_id"].map(exam_ts)

# timeslots (all 7 days x 7 slots; flag the ones used)
used_ts = set(exams.ts_id)
ts_rows = []
for d in WEEKDAY:
    for s, (a, b) in SLOTS.items():
        ts_rows.append(dict(ts_id=f"{d}_{s}", date=d, weekday=WEEKDAY[d], slot_id=s, start=a, end=b,
                            duration_min=60, used_in_pdf=f"{d}_{s}" in used_ts, source="REAL (grid layout)"))
timeslots = pd.DataFrame(ts_rows)
req = assign.groupby("ts_id").size()
timeslots["invigilators_baseline"] = timeslots.ts_id.map(req).fillna(0).astype(int)
timeslots["invigilators_required"] = timeslots.ts_id.map(exams.groupby("ts_id").required_invigilators.sum()).fillna(0).astype(int)
persons = sorted(EXPECTED)
N_INV = len(persons)
timeslots["utilisation_of_40"] = (timeslots.invigilators_required / N_INV).round(3)
timeslots["utilisation_baseline_of_40"] = (timeslots.invigilators_baseline / N_INV).round(3)

# courses
cg = exams.groupby("course_code")
courses = pd.DataFrame({
    "course_code": list(cg.groups),
    "course_title": [COURSES[c][0] for c in cg.groups],
    "instructors": [COURSES[c][1] for c in cg.groups],
    "date": [g.date.iloc[0] for _, g in cg], "slot_id": [g.slot_id.iloc[0] for _, g in cg],
    "ts_id": [g.ts_id.iloc[0] for _, g in cg],
    "n_students_total": [g.students_seated.sum() if not g.is_ger.iloc[0] else np.nan for _, g in cg],
    "n_halls": [len(g) for _, g in cg], "is_ger": [bool(g.is_ger.iloc[0]) for _, g in cg]})
assert all(g.ts_id.nunique() == 1 for _, g in cg), "a course spans several time slots"
courses["dept_prefix"] = courses.course_code.str.extract(r"^([A-Z]+)")[0]
courses["level_digit"] = courses.course_code.str.extract(r"(\d)\d\d")[0]
courses["source"] = np.where(courses.is_ger, "REAL (partial)", "REAL")
courses["exam_type"] = np.where(courses.is_ger, "INVIGILATION_ONLY_GER", "STUDENT_SEATING")
courses = courses.sort_values(["date", "slot_id", "course_code"]).reset_index(drop=True)

# halls
hh = exams.groupby("hall_id")
halls = pd.DataFrame({"hall_id": sorted(hh.groups)})
halls["code_prefix"] = halls.hall_id.str[0]
halls["code_suffix"] = halls.hall_id.str[-1]
halls["max_seated_observed"] = halls.hall_id.map(hh.students_seated.max()).astype(int)
halls["n_exam_sessions"] = halls.hall_id.map(hh.size())
halls["capacity_lower_bound"] = halls.max_seated_observed
halls["capacity_assumed"] = (np.ceil(halls.max_seated_observed * 1.05 / 10) * 10).astype(int)
halls["capacity_source"] = "ASSUMED (lower bound +5%, rounded up to 10) - replace with real value"
halls["source"] = "REAL (hall ids) + ASSUMED (capacity)"

# invigilators
g = assign.merge(exams[["exam_id", "date"]], on="exam_id").groupby("person_id")
inv = pd.DataFrame({"person_id": persons})
for role, col in [("PROTECTOR", "n_protector_duties"), ("SUPERVISOR", "n_supervisor_duties"),
                  ("PROTECTOR_GER", "n_ger_duties")]:
    inv[col] = inv.person_id.map(assign[assign.role == role].groupby("person_id").size()).fillna(0).astype(int)
inv["n_total_duties"] = inv.n_protector_duties + inv.n_supervisor_duties + inv.n_ger_duties
inv["n_exam_days"] = inv.person_id.map(g.date.nunique())
inv["source"] = "DERIVED (names removed - IDs only)"

# ----------------------------------------------------- SYNTHETIC: STUDENTS ----
POOL_SIZE = {"CS_L1": 560, "CS_L2": 540, "CSDS_UP": 230, "SW_IT": 140}
POOL_LEVEL = {"CS_L1": "1", "CS_L2": "2", "CSDS_UP": "3-4", "SW_IT": "2-4"}
CROSS = {"CS_L1": ["CS_L2"], "CS_L2": ["CS_L1", "CSDS_UP"], "CSDS_UP": ["CS_L2", "SW_IT"], "SW_IT": ["CS_L2", "CSDS_UP"]}
CROSS_RATE = 0.03
def pool_of(code):
    if code.startswith("CSAI 1"): return "CS_L1"
    if code.startswith(("CSAI 2", "DSAI 203")): return "CS_L2"
    if code.startswith(("CSAI", "DSAI")): return "CSDS_UP"
    return "SW_IT"
pool_ids, base, k = {}, {}, 1
for p, n in POOL_SIZE.items():
    pool_ids[p] = [f"STU_{k + i:04d}" for i in range(n)]; k += n
    base[p] = rng.random(n)                                  # per-student "course-load" propensity
students = pd.DataFrame([dict(student_id=s, pool=p, level_estimate=POOL_LEVEL[p], source="SYNTHETIC")
                         for p, ids in pool_ids.items() for s in ids])
busy, perday = defaultdict(set), defaultdict(lambda: defaultdict(int))

def select(pool, n, date, slot, taken):
    ids = pool_ids[pool]
    ok = np.array([((date, slot) not in busy[s]) and perday[s][date] < 2 and s not in taken for s in ids])
    if ok.sum() < n: raise RuntimeError(f"pool {pool} too small for {n} seats ({date} {slot})")
    score = np.where(ok, base[pool] + rng.normal(0, 0.25, len(ids)), -np.inf)
    return [ids[i] for i in np.argsort(-score)[:n]]

reg = []
real_courses = courses[~courses.is_ger].sort_values("n_students_total", ascending=False)
for _, c in real_courses.iterrows():
    T, code, d, sl = int(c.n_students_total), c.course_code, c.date, c.slot_id
    own = pool_of(code)
    n_cross = round(CROSS_RATE * T) if T >= 50 else 0
    chosen = set()
    for i, cp in enumerate(CROSS[own]):
        part = n_cross // len(CROSS[own]) + (1 if i < n_cross % len(CROSS[own]) else 0)
        chosen |= set(select(cp, part, d, sl, chosen))
    chosen |= set(select(own, T - len(chosen), d, sl, chosen))
    for s in chosen:
        busy[s].add((d, sl)); perday[s][d] += 1
        reg.append((s, code))
registrations = pd.DataFrame(reg, columns=["student_id", "course_code"])
# baseline seating: random split of each course's students over its halls, matching the REAL seat counts
seat = []
for code, grp in exams[~exams.is_ger].groupby("course_code"):
    stu = registrations[registrations.course_code == code].student_id.tolist()
    rng.shuffle(stu); pos = 0
    for _, e in grp.sort_values("hall_id").iterrows():
        for s in stu[pos:pos + int(e.students_seated)]: seat.append((s, code, e.exam_id, e.hall_id))
        pos += int(e.students_seated)
seating = pd.DataFrame(seat, columns=["student_id", "course_code", "baseline_exam_id", "baseline_hall_id"])
registrations = registrations.merge(seating, on=["student_id", "course_code"])
registrations["source"] = "SYNTHETIC"
registrations = registrations.sort_values(["course_code", "baseline_exam_id", "student_id"]).reset_index(drop=True)
students = students[students.student_id.isin(registrations.student_id)].reset_index(drop=True)
students["n_exams"] = students.student_id.map(registrations.groupby("student_id").size())

# ------------------------------------------------ SYNTHETIC: TA AVAILABILITY --
duty = set(zip(assign.person_id, assign.ts_id))
av = []
for p in persons:
    for ts in sorted(used_ts):
        if (p, ts) in duty: av.append((p, ts, 1, "DERIVED (has baseline duty)"))
        else: av.append((p, ts, 0 if rng.random() < 0.15 else 1, "SYNTHETIC"))
availability = pd.DataFrame(av, columns=["person_id", "ts_id", "available", "source"])
avail_cnt = availability.groupby("ts_id").available.sum()
timeslots["invigilators_available_synthetic"] = timeslots.ts_id.map(avail_cnt)
timeslots["slack_synthetic"] = timeslots.invigilators_available_synthetic - timeslots.invigilators_required

# ------------------------------------------------ SYNTHETIC: DISRUPTIONS -----
sc = []
av_idx = availability.set_index(["person_id", "ts_id"]).available
busy_people = assign.groupby("ts_id").person_id.apply(set).to_dict()
cand = []
for _, a in assign.iterrows():
    free = [p for p in persons if p not in busy_people[a.ts_id] and av_idx[(p, a.ts_id)] == 1]
    if free: cand.append((a, len(free)))
for j in rng.choice(len(cand), 10, replace=False):
    a, nfree = cand[j]
    sc.append(dict(type="TA_UNAVAILABLE", ts_id=a.ts_id, person_id=a.person_id, hall_id="", affected_exam_id=a.exam_id,
                   role=a.role, n_feasible_replacements=nfree))
hall_cap = halls.set_index("hall_id").capacity_assumed
used_by_ts = exams.groupby("ts_id").hall_id.apply(set).to_dict()
hc = []
for _, e in exams[~exams.is_ger].iterrows():
    alts = [h for h in hall_cap.index if h not in used_by_ts[e.ts_id] and hall_cap[h] >= e.students_seated]
    if alts: hc.append((e, len(alts)))
for j in rng.choice(len(hc), 6, replace=False):
    e, nalt = hc[j]
    sc.append(dict(type="HALL_UNAVAILABLE", ts_id=e.ts_id, person_id="", hall_id=e.hall_id, affected_exam_id=e.exam_id,
                   role="", n_feasible_replacements=nalt))
scen = pd.DataFrame(sc); scen.insert(0, "scenario_id", [f"SC{i:02d}" for i in range(1, len(scen) + 1)])
scen["source"] = "SYNTHETIC"


# ---------------------------------------- SYNTHETIC: INJECTED STUDENT CONFLICTS --
real_ex = exams[~exams.is_ger]
cap = halls.set_index("hall_id").capacity_assumed
seated = real_ex.set_index("exam_id").students_seated.astype(int).to_dict()
exam_hall = real_ex.set_index("exam_id").hall_id.to_dict()
sections = real_ex.groupby("course_code").exam_id.apply(list).to_dict()
course_ts = real_ex.groupby("course_code").ts_id.first().to_dict()
course_date = real_ex.groupby("course_code").date.first().to_dict()
stu_courses = registrations.groupby("student_id").course_code.apply(list).to_dict()
students_list = sorted(stu_courses)
inj_rows, truth, used_s = [], [], set()
def spare_section(course):
    opts = [e for e in sections[course] if seated[e] < cap[exam_hall[e]]]
    return opts[rng.integers(len(opts))] if opts else None
def inject(kind, cid):
    for _ in range(5000):
        s_ = students_list[rng.integers(len(students_list))]
        if s_ in used_s: continue
        cs = stu_courses[s_]
        if kind == "SAME_SLOT_OVERLAP":
            a = cs[rng.integers(len(cs))]
            if sum(course_date[c] == course_date[a] for c in cs) != 1: continue   # keep the case "clean": overlap only
            cands = [c for c in sections if course_ts[c] == course_ts[a] and c not in cs]
            mine = [a]
        else:
            bd = defaultdict(list)
            for c in cs: bd[course_date[c]].append(c)
            days = [d for d, l in bd.items() if len(l) == 2]
            if not days: continue
            d = days[rng.integers(len(days))]; mine = bd[d]; my_ts = {course_ts[c] for c in mine}
            cands = [c for c in sections if course_date[c] == d and course_ts[c] not in my_ts and c not in cs]
        if not cands: continue
        newc = cands[rng.integers(len(cands))]
        e = spare_section(newc)
        if e is None: continue
        seated[e] += 1; used_s.add(s_)
        inj_rows.append(dict(student_id=s_, course_code=newc, baseline_exam_id=e, baseline_hall_id=exam_hall[e],
                             source="SYNTHETIC (injected conflict)", is_injected=True, conflict_id=cid))
        allc = mine + [newc]
        truth.append(dict(conflict_id=cid, conflict_type=kind, student_id=s_, courses_involved=" | ".join(allc),
                          date=course_date[newc], ts_ids=" | ".join(sorted({course_ts[c] for c in allc})),
                          n_exams_that_day=len(allc),
                          violated_constraint="3 (exam overlap)" if kind == "SAME_SLOT_OVERLAP" else "4 (max 2 exams/day)",
                          expected_detection="agent must flag it",
                          expected_handling="REPORT (hall seating cannot fix it: needs timetable change or make-up exam)",
                          source="SYNTHETIC"))
        return
    raise RuntimeError("could not inject " + kind)
for i in range(30): inject("SAME_SLOT_OVERLAP", f"CF{i + 1:02d}")
for i in range(30): inject("DAILY_LIMIT_EXCEEDED", f"CF{i + 31:02d}")
injected_conflicts = pd.DataFrame(truth)
regc = pd.concat([registrations.assign(is_injected=False, conflict_id=""), pd.DataFrame(inj_rows)], ignore_index=True)
regc = regc.sort_values(["course_code", "baseline_exam_id", "student_id"]).reset_index(drop=True)
def detect(df):
    t = df.assign(ts=df.course_code.map(course_ts), d=df.course_code.map(course_date))
    ov_ = set(t.groupby(["student_id", "ts"]).size().loc[lambda x: x > 1].reset_index().student_id)
    dl_ = set(t.groupby(["student_id", "d"]).size().loc[lambda x: x > 2].reset_index().student_id)
    return ov_, dl_
det_base = detect(registrations); det_inj = detect(regc)
want_ov = set(injected_conflicts[injected_conflicts.conflict_type == "SAME_SLOT_OVERLAP"].student_id)
want_dl = set(injected_conflicts[injected_conflicts.conflict_type == "DAILY_LIMIT_EXCEEDED"].student_id)

# --------------------------------------------- SYNTHETIC: HARDER TA SCENARIOS --
req_ts = timeslots.set_index("ts_id").invigilators_required.to_dict()
used_sorted = sorted(used_ts); dates_used = sorted({t.split("_")[0] for t in used_sorted})
PEAK_SLOTS = list(timeslots.sort_values("invigilators_required", ascending=False).ts_id[:3])
LEVELS = [("L1_MILD", 0.05), ("L2_MEDIUM", 0.10), ("L3_HARD", 0.20), ("L4_PEAK_STRESS", 0.10), ("L5_DAY_ABSENCES", 0.05)]
LEVEL_NOTE = {"L1_MILD": "5% random unavailable cells (feasible)", "L2_MEDIUM": "10% random (feasible)", "L3_HARD": "20% random (feasible, tight at the busiest slots)",
              "L4_PEAK_STRESS": "10% random + the 3 busiest slots pushed 1/2/3 people short (INFEASIBLE by design)",
              "L5_DAY_ABSENCES": "5% random + 5/8/12 TAs absent the whole busiest day (INFEASIBLE by design)"}
un_rows, summ = [], []
for lvl, p in LEVELS:
    for rep_ in (1, 2, 3):
        sid = f"{lvl}_R{rep_}"
        cells = [(pp, ts) for pp in persons for ts in used_sorted]
        target, un, cnt_ts = round(p * len(cells)), set(), defaultdict(int)
        for i_ in rng.permutation(len(cells)):          # base layer never drops a slot below its demand (stays feasible)
            if len(un) >= target: break
            pp, ts = cells[i_]
            if N_INV - cnt_ts[ts] - 1 >= req_ts[ts]: un.add((pp, ts)); cnt_ts[ts] += 1
        if lvl == "L4_PEAK_STRESS":      # push each of the 3 busiest slots exactly rep_ people short
            for ts in PEAK_SLOTS:
                have = {pp for pp, t in un if t == ts}
                need = (N_INV - req_ts[ts]) + rep_ - len(have)
                pool_ = [pp for pp in persons if pp not in have]
                if need > 0: un |= {(str(x), ts) for x in rng.choice(pool_, need, replace=False)}
        if lvl == "L5_DAY_ABSENCES":     # k TAs absent for the whole busiest day
            busiest = max(dates_used, key=lambda dd: max(req_ts[t] for t in used_sorted if t.startswith(dd)))
            for x in rng.choice(persons, (5, 8, 12)[rep_ - 1], replace=False):
                un |= {(str(x), ts) for ts in used_sorted if ts.startswith(busiest)}
        n_un_ts = defaultdict(int)
        for _, ts in un: n_un_ts[ts] += 1
        short = {ts: max(0, req_ts[ts] - (N_INV - n_un_ts[ts])) for ts in used_sorted}
        slack = {ts: (N_INV - n_un_ts[ts]) - req_ts[ts] for ts in used_sorted}
        summ.append(dict(scenario_id=sid, difficulty=lvl, replicate=rep_, description=LEVEL_NOTE[lvl],
                         n_unavailable_cells=len(un), pct_of_cells=round(len(un) / (N_INV * len(used_sorted)), 3),
                         n_baseline_duties_broken=sum(x in un for x in duty),
                         n_slots_short=sum(v > 0 for v in short.values()), total_shortage=sum(short.values()),
                         min_slack=min(slack.values()), necessarily_infeasible=sum(short.values()) > 0, source="SYNTHETIC"))
        for pp, ts in sorted(un):
            un_rows.append(dict(scenario_id=sid, person_id=pp, ts_id=ts, available=0, has_baseline_duty=(pp, ts) in duty,
                                source="SYNTHETIC"))
ta_scen = pd.DataFrame(un_rows); ta_summary = pd.DataFrame(summ)

# ------------------------------------------------------- OPEN DECISIONS -------
re_ = exams[~exams.is_ger]; NR = len(re_)
cnt = lambda c: int(re_[c].astype(bool).sum())
DEC = [
 ("What exactly is 'one supervisor per 25-30 students'?",
  "A) any invigilator (protector + supervisor)  |  B) only the PDF role SUPERVISOR  |  C) only PROTECTOR",
  "DECIDED = A with the minimum rule only (required = ceil(n/30)). Rule is implemented as data: rule_min_per_30 = ceil(n/30), rule_max_per_25 = max(min, floor(n/25)). It is evaluated separately for A, B and C (exams.ruleA/B/C_min_ok and _band_ok). Nothing is mixed - the environment must read ONE interpretation from its config.",
  "Environment config (pick A, B or C) after agreeing with the team and Dr. Yousry",
  f"Real baseline satisfies the MIN rule: A {cnt('ruleA_min_ok')}/{NR}, B {cnt('ruleB_min_ok')}/{NR}, C {cnt('ruleC_min_ok')}/{NR}. Within the min..max band: A {cnt('ruleA_band_ok')}/{NR}, B {cnt('ruleB_band_ok')}/{NR}, C {cnt('ruleC_band_ok')}/{NR}. Under B almost every hall would be non-compliant, because the university uses supervisors sparingly."),
 ("GER exams (5 sessions, no student counts)",
  "a) drop them  |  b) separate exam type: invigilation only  |  c) full exams with seating",
  "b) INVIGILATION_ONLY_GER: needs_student_assignment = False, no student-to-hall task. They still count for TA conflicts, TA load and hall occupancy (F005-F, G006-B).",
  "exams.exam_type / exams.needs_student_assignment",
  f"{NR} STUDENT_SEATING sessions + {len(exams) - NR} INVIGILATION_ONLY_GER sessions (8 duties)."),
 ("What should the agent do with a student conflict?",
  "report only  |  repair by moving the exam  |  both",
  "Ground truth says REPORT: hall seating cannot fix an overlap or a 3rd exam in a day. The agent is scored on detection (precision/recall vs injected_conflicts).",
  "injected_conflicts.expected_handling",
  "60 injected cases: 30 same-slot overlaps + 30 daily-limit violations; the baseline registrations have 0."),
 ("What if there are not enough TAs?",
  "invalid scenario  |  allow unfilled duties and score the % filled",
  "Scenarios that are necessarily infeasible are labelled (necessarily_infeasible = True) so the metric 'percentage of assignments filled' is meaningful.",
  "ta_scenario_summary.necessarily_infeasible",
  f"{int(ta_summary.necessarily_infeasible.sum())} of {len(ta_summary)} scenarios cannot be fully staffed even in theory."),
]
decisions = pd.DataFrame(DEC, columns=["decision", "options", "default used in this dataset", "where to change it", "what the data shows"])
decisions.insert(0, "#", range(1, len(decisions) + 1))
decisions.insert(2, "status", ["DECIDED - team MDP spec", "DECIDED - team MDP spec",
                               "PROPOSED in MDP spec v2 - confirm with Dr. Yousry", "PROPOSED in MDP spec v2 - confirm with Dr. Yousry"])

# ----------------------------------------------------------- VALIDATION ------
checks = []
def chk(name, expected, actual, note=""): checks.append((name, expected, actual, note))
real = exams[~exams.is_ger]
day_stu = real.groupby("date").students_seated.sum(); day_halls = real.groupby("date").hall_id.nunique()
chk("Students per day match PDF page headers (days matching)", 7, sum(day_stu[d] == PDF_HEADERS[d][1] for d in PDF_HEADERS))
chk("Halls per day match PDF page headers (days matching)", 7, sum(day_halls[d] == PDF_HEADERS[d][0] for d in PDF_HEADERS))
tot = assign.groupby("person_id").size(); sup = assign[assign.role == "SUPERVISOR"].groupby("person_id").size()
chk("Invigilators whose total duties match their own PDF page", 40, sum(tot.get(p, 0) == EXPECTED[p][0] for p in persons))
chk("Invigilators whose supervisor duties match their own PDF page", 40, sum(sup.get(p, 0) == EXPECTED[p][1] for p in persons))
chk("Total invigilator duties (sum of the 40 pages = 306)", 306, len(assign))
chk("Invigilator double-bookings (same person, same time slot)", 0, int((assign.groupby(["person_id", "ts_id"]).size() > 1).sum()))
chk("Hall double-bookings (two exams, same hall, same slot)", 0, int((exams.groupby(["hall_id", "ts_id"]).size() > 1).sum()))
for k_, nm_ in (("A", "all invigilators"), ("B", "SUPERVISOR role only"), ("C", "PROTECTOR role only")):
    chk(f"Ratio rule, interpretation {k_} ({nm_}): sessions meeting ceil(n/30)", "INFO", int(real[f"rule{k_}_min_ok"].astype(bool).sum()), f"of {len(real)}; band min..max: {int(real[f'rule{k_}_band_ok'].astype(bool).sum())}")
chk("Max students per protector in the real timetable", "<= 30", float(real.students_per_protector.max()))
chk("Sessions with students per protector below 25 (proposal says 25-30)", "INFO", int((real.students_per_protector < 25).sum()), f"of {len(real)} sessions")
chk("Persons with 1-2 supervisor duties each (all 40?)", 40, int(sum(1 <= sup.get(p, 0) <= 2 for p in persons)), "role is per exam, not per person")
chk("Duties per person range", "7-8", f"{tot.min()}-{tot.max()}")
chk("[synthetic] seats per exam == PDF student count (exams matching)", len(real),
    int((seating.groupby("baseline_exam_id").size().reindex(real.exam_id).values == real.students_seated.values).sum()))
ov = registrations.merge(exams[["exam_id", "ts_id", "date"]], left_on="baseline_exam_id", right_on="exam_id")
chk("[synthetic] students with two exams in the same slot", 0, int((ov.groupby(["student_id", "ts_id"]).size() > 1).sum()))
chk("[synthetic] student-days with more than 2 exams", 0, int((ov.groupby(["student_id", "date"]).size() > 2).sum()))
cap_viol = int((exams.merge(halls[["hall_id", "capacity_assumed"]], on="hall_id").pipe(
    lambda d: d.students_seated > d.capacity_assumed)).sum())
chk("[assumed] sessions above assumed hall capacity", 0, cap_viol)
chk("[synthetic] baseline schedule feasible vs availability (unavailable-but-assigned)", 0,
    int(sum(av_idx[(a.person_id, a.ts_id)] == 0 for _, a in assign.iterrows())))
top = timeslots.sort_values("invigilators_baseline", ascending=False).head(3)
peak = "; ".join(f"{r.date} {r.start}: {r.invigilators_baseline}/40" for _, r in top.iterrows())
chk("Peak demand in the university's own schedule (baseline)", "INFO", peak, "almost no slack")
topr = timeslots.sort_values("invigilators_required", ascending=False).head(3)
chk("Peak demand under the ceil(n/30) rule", "INFO", "; ".join(f"{r.date} {r.start}: {r.invigilators_required}/40" for _, r in topr.iterrows()), "")

chk("[conflict test] injected student conflicts in registrations_with_conflicts", 60, len(injected_conflicts))
chk("[conflict test] detector finds exactly the injected overlaps", True, det_inj[0] == want_ov)
chk("[conflict test] detector finds exactly the injected daily-limit cases", True, det_inj[1] == want_dl)
chk("[conflict test] conflicts found in the clean baseline registrations", 0, len(det_base[0]) + len(det_base[1]))
over_ = regc.groupby("baseline_exam_id").size().rename("n").reset_index().merge(exams[["exam_id", "hall_id"]], left_on="baseline_exam_id", right_on="exam_id")
chk("[conflict test] sessions above assumed capacity after injection", 0, int((over_.n > over_.hall_id.map(cap)).sum()))
chk("[scenarios] harder TA scenarios (5 levels x 3 replicates)", 15, len(ta_summary))
chk("[scenarios] scenarios that cannot be fully staffed even in theory", "INFO", int(ta_summary.necessarily_infeasible.sum()), "agent is scored on % of duties filled")
chk("Total required invigilators: ceil(n/30), GER fixed at real count", 208, int(exams.required_invigilators.sum()), "baseline uses 306")
chk("Sessions where the baseline uses more than the rule requires", "INFO", int((exams.baseline_minus_required > 0).sum()), f"of {len(exams)}")
chk("Student-seating sessions / invigilation-only (GER) sessions", "INFO", f"{int(exams.needs_student_assignment.sum())} / {int((~exams.needs_student_assignment).sum())}")

# ------------------------------------------------------------ DATA GAPS ------
GAPS = [
 ("Hall capacities", "Constraint 2 (hall capacity) and the overcrowding penalty", "CRITICAL",
  "PDF gives room names and seated counts only", "capacity_lower_bound = largest seated count seen; capacity_assumed = +5% rounded up to 10", "ASSUMED",
  "Official EXAM seating capacity of every hall"),
 ("Full hall inventory", "Agent needs the set of halls it may choose from in each slot", "CRITICAL",
  "PDF lists only halls that were used (19 halls)", "Treated these 19 halls as the whole inventory; a hall is free whenever it is not used", "ASSUMED",
  "List of ALL halls available for exams + blocked halls/slots"),
 ("Student registrations (who sits which exam)", "Constraints 3 (overlap) and 4 (max 2 exams/day) and student-to-hall assignment", "CRITICAL",
  "PDF has only seat counts per hall, no students", "Synthetic anonymised students (STU_xxxx) with registrations; every course/hall count equals the PDF exactly; 0 overlaps, max 2 exams/day in the baseline. Conflict test: registrations_with_conflicts adds 30 same-slot overlaps + 30 daily-limit cases, with ground truth in injected_conflicts", "SYNTHETIC",
  "Anonymised export (student_id, course) for the same semester; program/level per student"),
 ("Invigilator availability and limits", "Constraint 1 (TA conflicts), re-planning when availability changes", "CRITICAL",
  "Nothing about who can/cannot work when", "Synthetic: ~15% of free slots marked unavailable; baseline duties always available in ta_availability (easy, feasible case). 15 harder scenarios (5 levels x 3 replicates, some necessarily infeasible) in ta_availability_scenarios", "SYNTHETIC",
  "Each TA's unavailable slots, max duties per day/week, min rest, qualifications"),
 ("Who may invigilate (size of the pool)", "Feasibility: the university's own schedule needs 40/40 people on Sun 8 Nov 13:30 (39 on Sat 14 Nov 11:00); under the ceil(n/30) rule the peak is 37/40", "CRITICAL",
  "Only P01-P40 appear", "Assumed no one else can substitute", "ASSUMED",
  "Can faculty / extra TAs be used? Otherwise one absence at a peak slot has no repair"),
 ("Official staffing rule", "Constraint 5 (supervision ratio)", "IMPORTANT",
  "Proposal says 1 per 25-30 students, data does not follow a 25-30 band", "DECIDED by the team: interpretation A (PROTECTOR + SUPERVISOR both count), minimum only: required = ceil(n/30) -> exams.required_invigilators. B/C flags kept for reference only. Still worth confirming with Dr. Yousry", "DERIVED",
  "Official rule for protectors per hall and when a supervisor is required; suggest rewriting constraint 5 as '>= ceil(n/30) protectors'"),
 ("Meaning of roles", "Reward / fairness design", "IMPORTANT",
  "PDF uses Protector / Supervisor / Protector (GER)", "Observed: role is per exam, every person is Supervisor in 1-2 exams and has 7-8 duties (looks like a fairness rule)", "DERIVED",
  "Confirm: is supervisor a roving role? is there an explicit fair-load rule?"),
 ("GER exams (SCH 105/210/211/244/261/281)", "They consume 8 invigilator duties and halls F005-F/G006-B", "IMPORTANT",
  "Appear only in invigilator pages: no student count, no instructor, not in the timetable grid", "Added as 5 sessions of a separate type INVIGILATION_ONLY_GER (no student-to-hall task); counted for TA load, conflicts and hall occupancy", "REAL (partial)",
  "GER timetable (halls, students) or confirmation they are fixed pre-assigned duties"),
 ("More timetables / past semesters", "Proposal promises evaluation on different sizes with repeated runs", "IMPORTANT",
  "Only Fall 2026 midterms (7 days, 4,949 seat-exams)", "Use as one instance; build smaller/larger instances by sub-sampling days or scaling", "-",
  "Fall 2026 finals and earlier semesters (same format)"),
 ("Student program / level", "Which exams can overlap for the same student", "IMPORTANT",
  "Not in PDF", "Guessed from the course-code level digit and department prefix (4 synthetic pools, 3% cross-level retakers)", "SYNTHETIC",
  "Program/level of students, or the real enrollment list"),
 ("Hall attributes (building, floor, distance, type)", "Travel between back-to-back duties; special rooms", "NICE",
  "Only the code, e.g. G006-B", "code_prefix (G/F/S) and code_suffix (B-F) kept raw - no meaning assumed. One exam per hall per slot holds 100% in the data", "-",
  "Hall master data"),
 ("Exam duration / gaps", "Slot model", "NICE",
  "All midterms are 60 min with 15 min gaps", "Slot table built from that", "DERIVED", "Durations for finals (may differ)"),
 ("Invigilator identity", "Privacy", "NICE",
  "PDF has full names", "Names removed on purpose: IDs P01-P40 only (same promise as for students in the proposal)", "-", "-"),
]
gaps = pd.DataFrame(GAPS, columns=["gap", "why it matters for the project", "severity", "what the PDF gives",
                                   "how this dataset fills it", "status in dataset", "what to ask the university"])
gaps.insert(0, "#", range(1, len(gaps) + 1))
val = pd.DataFrame(checks, columns=["check", "expected", "actual", "note"])

# ------------------------------------------------------------------ OUTPUT ---
os.makedirs(OUTDIR, exist_ok=True)
stage = "/home/claude/csv"; shutil.rmtree(stage, ignore_errors=True); os.makedirs(stage)
tables = {"timeslots": timeslots, "halls": halls, "courses": courses, "exams": exams, "invigilators": inv,
          "baseline_assignments": assign, "ta_availability": availability, "students": students,
          "registrations": registrations, "registrations_with_conflicts": regc, "injected_conflicts": injected_conflicts,
          "disruption_scenarios": scen, "ta_availability_scenarios": ta_scen, "ta_scenario_summary": ta_summary,
          "decisions": decisions, "data_gaps": gaps, "validation_checks": val}
for n, df in tables.items(): df.to_csv(f"{stage}/{n}.csv", index=False, encoding="utf-8")
shutil.copy(__file__, f"{stage}/generate_dataset.py")
with zipfile.ZipFile(f"{OUTDIR}/exam_scheduling_dataset_csv.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(os.listdir(stage)): z.write(f"{stage}/{f}", f"exam_scheduling_dataset/{f}")

README = [
 ("RL Exam Seating & Invigilation Scheduling - working dataset", "title"),
 ("Built from the university's Fall 2026 midterm schedule PDF (CSAI faculty, 7-14 Nov 2026) + clearly-labelled synthetic tables for what the university did not give us.", ""),
 ("", ""),
 ("SOURCE TAGS (column `source` in every table)", "h"),
 ("REAL = copied from the PDF   |   DERIVED = computed from REAL data   |   ASSUMED = documented assumption, replace when the real value arrives   |   SYNTHETIC = random (seed 42), reproducible with generate_dataset.py", ""),
 ("", ""),
 ("SHEETS", "h"),
 ("timeslots - 7 exam days x 7 slots; invigilators_baseline (university schedule, 306) vs invigilators_required (rule ceil(n/30), 208); utilisation; synthetic slack vs required", ""),
 ("halls - the 19 halls seen in the PDF; capacity is ASSUMED (lower bound from seated counts)", ""),
 ("courses - one row per course (1 course = 1 date+slot), total students, number of halls", ""),
 ("exams - one row per exam SESSION (course x hall x slot) = the unit the agent staffs. exam_type: STUDENT_SEATING (67) or INVIGILATION_ONLY_GER (5). required_invigilators = ceil(n/30) (GER: fixed at the real count) - this is the number the environment uses; n_invigilators = what the university actually used; ruleA/B/C_* flags kept for reference (team chose A)", ""),
 ("invigilators - P01-P40 with duty counts (names removed)", ""),
 ("baseline_assignments - the university's real invigilator assignment (306 duties): use as baseline / ground truth for the greedy + RL comparison", ""),
 ("ta_availability - EASY case: SYNTHETIC unavailability per (person, time slot); baseline duties are always available (feasible by construction)", ""),
 ("students / registrations - SYNTHETIC anonymised students, course registrations and a baseline seating that matches the real seat counts", ""),
 ("disruption_scenarios - 10 TA-unavailable + 6 hall-unavailable events for the 'schedule changes' test (each has >=1 feasible repair)", ""),
 ("decisions - 4 open decisions for the team and Dr. Yousry (ratio rule meaning, GER treatment, conflict handling, understaffing) + the default this dataset uses", ""),
 ("registrations_with_conflicts + injected_conflicts - registrations plus 60 deliberately injected student conflicts (30 same-slot overlaps, 30 daily-limit) and their ground truth", ""),
 ("ta_availability_scenarios + ta_scenario_summary - 15 harder TA scenarios (5 difficulty levels x 3 replicates, unavailable cells only); summary says which ones cannot be fully staffed", ""),
 ("data_gaps - what is still missing, why it matters, how we filled it, what to ask the university", ""),
 ("validation_checks - consistency checks against the PDF (live formulas for per-day totals)", ""),
 ("", ""),
 ("JOIN KEYS", "h"),
 ("exams.exam_id <- baseline_assignments.exam_id, registrations.baseline_exam_id   |   exams.hall_id -> halls   |   exams.ts_id -> timeslots, ta_availability   |   exams.course_code -> courses, registrations   |   person_id -> invigilators, ta_availability", ""),
 ("", ""),
 ("HOW THE ENVIRONMENT CAN USE IT", "h"),
 ("Instance = exams (what must be staffed) + halls (capacity) + invigilators x ta_availability (who can work) + registrations (who sits what). baseline_assignments gives the 'human' schedule to compare against; students/registrations baseline columns are only a reference solution.", ""),
 ("Required invigilators per exam = exams.required_invigilators (ceil(students/30); PROTECTOR and SUPERVISOR both count; GER = fixed real count). The university schedule (306 duties) is over-staffed vs this rule (208): use it as a baseline for quality, not as the target.", ""),
]
with pd.ExcelWriter(f"{OUTDIR}/exam_scheduling_dataset.xlsx", engine="openpyxl") as xw:
    pd.DataFrame({"README": [t for t, _ in README]}).to_excel(xw, sheet_name="README", index=False)
    for n in ["timeslots", "halls", "courses", "exams", "invigilators", "baseline_assignments", "ta_availability",
              "students", "registrations", "registrations_with_conflicts", "injected_conflicts", "disruption_scenarios",
              "ta_availability_scenarios", "ta_scenario_summary", "decisions", "data_gaps"]:
        tables[n].to_excel(xw, sheet_name=n, index=False)
    wb = xw.book
    ws = wb.create_sheet("validation_checks")
    F, B = "Arial", "Arial"
    ws["A1"] = "Per-day totals vs PDF page headers (live formulas on sheet 'exams')"; ws["A1"].font = Font(name=F, bold=True, size=12)
    hdr = ["Date", "Weekday", "PDF header: students", "Dataset: students", "Match", "PDF header: halls", "Dataset: halls", "Match"]
    for j, h in enumerate(hdr, 1): ws.cell(3, j, h)
    ec = {c: get_column_letter(i + 1) for i, c in enumerate(exams.columns)}
    for i, d in enumerate(PDF_HEADERS):
        r = 4 + i
        ws.cell(r, 1, d); ws.cell(r, 2, WEEKDAY[d]); ws.cell(r, 3, PDF_HEADERS[d][1])
        ws.cell(r, 4, f"=SUMIFS(exams!${ec['students_seated']}:${ec['students_seated']},exams!${ec['date']}:${ec['date']},A{r})")
        ws.cell(r, 5, f'=IF(C{r}=D{r},"PASS","FAIL")'); ws.cell(r, 6, PDF_HEADERS[d][0]); ws.cell(r, 7, int(day_halls[d]))
        ws.cell(r, 8, f'=IF(F{r}=G{r},"PASS","FAIL")')
    ws.cell(11, 1, "Total"); ws.cell(11, 3, "=SUM(C4:C10)"); ws.cell(11, 4, "=SUM(D4:D10)"); ws.cell(11, 5, '=IF(C11=D11,"PASS","FAIL")')
    ws.cell(12, 1, "Dataset halls per day (col G) computed in Python by generate_dataset.py; PDF headers (C, F) typed from the PDF.")
    ws.cell(12, 1).font = Font(name=F, italic=True, size=9)
    ws.cell(14, 1, "Other consistency checks (computed by generate_dataset.py)"); ws.cell(14, 1).font = Font(name=F, bold=True, size=12)
    for j, h in enumerate(["Check", "Expected", "Actual", "Result", "Note"], 1): ws.cell(15, j, h)
    for i, (n, e, a, note) in enumerate(checks):
        r = 16 + i
        ws.cell(r, 1, n); ws.cell(r, 2, e); ws.cell(r, 3, a); ws.cell(r, 5, note)
        ws.cell(r, 4, f'=IF(OR(B{r}="INFO",B{r}="<= 30",B{r}="7-8"),"INFO",IF(B{r}=C{r},"PASS","FAIL"))')
    # --- styling
    hf = PatternFill("solid", fgColor="1F3864")
    for s in wb.worksheets:
        for row in s.iter_rows():
            for c in row:
                if c.font is None or c.font.name != F or not c.font.bold:
                    c.font = Font(name=F, size=10, bold=c.font.bold if c.font else False,
                                  italic=c.font.italic if c.font else False)
    for s in wb.worksheets:
        head_rows = [3, 15] if s.title == "validation_checks" else [1]
        for hr in head_rows:
            for c in s[hr]:
                if c.value is not None:
                    c.fill = hf; c.font = Font(name=F, bold=True, color="FFFFFF", size=10)
                    c.alignment = Alignment(wrap_text=True, vertical="center")
        if s.title not in ("README", "validation_checks"): s.freeze_panes = "A2"; s.auto_filter.ref = s.dimensions
        for col in s.columns:
            w = max((len(str(c.value)) for c in col[:300] if c.value is not None), default=8)
            s.column_dimensions[col[0].column_letter].width = min(max(w + 2, 8), 46)
    wr = wb["README"]; wr.column_dimensions["A"].width = 150
    for row in wr.iter_rows(min_row=2):
        row[0].alignment = Alignment(wrap_text=True, vertical="top")
    for i, (t, kind) in enumerate(README, 2):
        if kind in ("title", "h"): wr.cell(i, 1).font = Font(name=F, bold=True, size=13 if kind == "title" else 11)
    wr["A1"].value = "README"
    wg = wb["data_gaps"]
    for col, w in zip("ABCDEFGH", [5, 34, 44, 11, 40, 60, 16, 52]): wg.column_dimensions[col].width = w
    for row in wg.iter_rows(min_row=2):
        for c in row: c.alignment = Alignment(wrap_text=True, vertical="top")
    sev = {"CRITICAL": "F8CBAD", "IMPORTANT": "FFE699", "NICE": "E2EFDA"}
    for r in range(2, wg.max_row + 1): wg.cell(r, 4).fill = PatternFill("solid", fgColor=sev[wg.cell(r, 4).value])
    wd = wb["decisions"]
    for col, w in zip("ABCDEFG", [5, 34, 30, 52, 70, 40, 70]): wd.column_dimensions[col].width = w
    for row in wd.iter_rows(min_row=2):
        for c in row: c.alignment = Alignment(wrap_text=True, vertical="top")
    wv = wb["validation_checks"]
    for col, w in zip("ABCDEFGH", [62, 16, 22, 16, 60, 18, 16, 10]): wv.column_dimensions[col].width = w
    for r in range(16, 16 + len(checks)): wv.cell(r, 5).alignment = Alignment(wrap_text=True, vertical="top")
    order = ["README", "decisions", "data_gaps", "validation_checks", "exams", "courses", "halls", "timeslots", "invigilators", "baseline_assignments", "students", "registrations", "registrations_with_conflicts", "injected_conflicts", "ta_availability", "ta_availability_scenarios", "ta_scenario_summary", "disruption_scenarios"]
    wb._sheets = [wb[n] for n in order]

print(val.to_string())
print(timeslots.sort_values("utilisation_of_40", ascending=False).head(6)[["ts_id", "invigilators_required", "utilisation_of_40", "slack_synthetic"]])
print(halls[["hall_id", "max_seated_observed", "capacity_assumed", "n_exam_sessions"]].to_string())
print(len(exams), len(assign), len(students), len(registrations), len(availability), len(scen))
print(inv[["n_total_duties", "n_supervisor_duties"]].describe().loc[["min", "max"]])
