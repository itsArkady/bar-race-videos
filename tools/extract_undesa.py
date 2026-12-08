"""Extract 'immigrants in <destination> by country of origin' from the UN DESA
International Migrant Stock 2024 workbook into a wide CSV the renderer reads.

usage: python tools/extract_undesa.py "Australia" [more destinations...]
       python tools/extract_undesa.py --list
"""
import csv, sys, re
from pathlib import Path
import openpyxl, pycountry

ROOT = Path(__file__).resolve().parent.parent
XLSX = ROOT / "data" / "undesa_stock_2024.xlsx"
YEARS = [1990, 1995, 2000, 2005, 2010, 2015, 2020, 2024]

SHORT = {
    "United States of America": "USA", "United Kingdom": "United Kingdom",
    "China, Hong Kong SAR": "Hong Kong", "China, Macao SAR": "Macao",
    "China, Taiwan Province of China": "Taiwan", "Republic of Korea": "South Korea",
    "Dem. People's Republic of Korea": "North Korea", "Iran (Islamic Republic of)": "Iran",
    "Viet Nam": "Vietnam", "Russian Federation": "Russia", "Syrian Arab Republic": "Syria",
    "Lao People's Democratic Republic": "Laos", "Türkiye": "Turkey",
    "Bolivia (Plurinational State of)": "Bolivia", "Venezuela (Bolivarian Republic of)": "Venezuela",
    "United Republic of Tanzania": "Tanzania", "Democratic Republic of the Congo": "DR Congo",
    "Republic of Moldova": "Moldova", "Netherlands (Kingdom of the)": "Netherlands",
    "Czechia": "Czechia", "Bosnia and Herzegovina": "Bosnia", "North Macedonia": "North Macedonia",
    "State of Palestine": "Palestine", "Brunei Darussalam": "Brunei", "Côte d'Ivoire": "Ivory Coast",
    "Micronesia (Fed. States of)": "Micronesia", "United Arab Emirates": "UAE",
    "Kosovo (under UNSC res. 1244)": "Kosovo",
}

def clean(s):
    return re.sub(r"\*+$", "", str(s)).strip()

def iso2(code):
    c = pycountry.countries.get(numeric=f"{int(code):03d}")
    if c: return c.alpha_2.lower()
    return {412: "xk"}.get(int(code), "")

def rows():
    wb = openpyxl.load_workbook(XLSX, read_only=True)
    ws = wb["Table 1"]
    for r in ws.iter_rows(min_row=12, values_only=True):
        if r[1] is None: continue
        yield clean(r[1]), r[4], clean(r[5]), r[6], r[7:15]

def main():
    args = sys.argv[1:]
    if args == ["--list"]:
        print("\n".join(sorted({d for d, dc, *_ in rows() if dc and int(dc) < 900})))
        return
    want = {a.lower(): a for a in args}
    out = {a: [] for a in want}
    for dest, dcode, origin, ocode, vals in rows():
        key = dest.lower()
        short = SHORT.get(dest, dest).lower()
        k = key if key in want else short if short in want else None
        if k is None or ocode is None or int(ocode) >= 900: continue
        code = iso2(ocode)
        if not code: continue
        vals = [int(v) if isinstance(v, (int, float)) else 0 for v in vals]
        if max(vals) <= 0: continue
        out[k].append([SHORT.get(origin, origin), code] + vals)
    for k, data in out.items():
        if not data:
            print(f"!! no rows for {want[k]}"); continue
        data.sort(key=lambda r: -r[-1])
        p = ROOT / "data" / f"immigrants_{re.sub(r'[^a-z0-9]+', '_', k)}.csv"
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["name", "code"] + YEARS); w.writerows(data)
        print(f"{p.name}: {len(data)} origins; top 2024: " + ", ".join(f"{r[0]} {r[-1]:,}" for r in data[:5]))

main()
