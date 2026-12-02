"""Bloomberg history, stage 1: Excel files that download, on a Bloomberg terminal, the three fields needed to find
acquisition events of fiscal 2002-2009 (total assets, goodwill, cash paid for acquisitions; fiscal 2001-2012,
original-reported values) for every company that was in the Russell 3000 at a year end 2001-2009.

Input : data/bloomberg/bloomberg_univers.xlsx (index members, values pasted; licensed, not in the repository)
Output: outputs/bloomberg_history/stage1_partN.xlsx (formulas only, no data)
"""
from pathlib import Path
import openpyxl
from openpyxl.styles import Font

ROOT = Path(__file__).resolve().parents[1]
YEARS = range(2001, 2013)
FIELDS = [("assets", "BS_TOT_ASSET"), ("goodwill", "BS_GOODWILL"), ("cash_acq", "CF_CASH_FOR_ACQUIS_SUBSIDIARIES")]
STATIC = [("name", "NAME"), ("gics_sector", "GICS_SECTOR_NAME"), ("figi", "ID_BB_GLOBAL")]
N_FILES = 5


def universe():
    ws = openpyxl.load_workbook(ROOT / "data/bloomberg/bloomberg_univers.xlsx", data_only=True)["univers"]
    hdr = [c.value for c in ws[1]]
    first_year = {}
    for j, h in enumerate(hdr):
        if h and "Russell" in str(h):
            y = int(str(h)[-4:])
            for r in ws.iter_rows(min_row=2, values_only=True):
                if r[j]:
                    t = str(r[j]).strip()
                    # live tickers -> composite US ticker ('ZUMZ UW' -> 'ZUMZ'); delisted codes kept as returned
                    base = t if t[0].isdigit() else t.split()[0]
                    first_year[base] = min(y, first_year.get(base, 9999))
    return sorted(first_year.items())


def main():
    tickers = universe()
    out = ROOT / "outputs/bloomberg_history"
    out.mkdir(parents=True, exist_ok=True)
    size = -(-len(tickers) // N_FILES)
    for k in range(N_FILES):
        part = tickers[k * size:(k + 1) * size]
        wb = openpyxl.Workbook()
        rd = wb.active
        rd.title = "LISEZ-MOI"
        for line in [
            f"HISTORIQUE BLOOMBERG - étape 1, fichier {k + 1} sur {N_FILES} ({len(part)} entreprises)",
            "1. Ouvrir sur le terminal (Excel avec l'add-in Bloomberg connecté). Onglet 'data'.",
            "2. Attendre que les cellules '#N/A Requesting Data...' se remplissent (plusieurs minutes).",
            "3. Tout sélectionner dans l'onglet 'data' (Ctrl+A), copier, puis Collage spécial > Valeurs.",
            "4. Enregistrer et envoyer le fichier.",
            "Cellules vides ou '#N/A Field Not Applicable' : normal (entreprise pas encore cotée, pas de goodwill...).",
            "Si '#N/A Limit' ou 'Daily capacity reached' apparaît : arrêter et reprendre ce fichier le lendemain.",
        ]:
            rd.append([line])
        ws = wb.create_sheet("data")
        head = ["bloomberg_ticker", "first_index_year"] + [s for s, _ in STATIC] + \
               [f"{v}_{y}" for v, _ in FIELDS for y in YEARS]
        ws.append(head)
        for c in ws[1]:
            c.font = Font(bold=True)
        for i, (base, fy) in enumerate(part, start=2):
            row = [f"{base} Equity" if " " in base else f"{base} US Equity", fy]
            row += [f'=BDP($A{i},"{code}")' for _, code in STATIC]
            row += [f'=BDP($A{i},"{code}","EQY_FUND_YEAR",{y},"FUND_PER","Y","FILING_STATUS","OR")'
                    for _, code in FIELDS for y in YEARS]
            ws.append(row)
        ws.freeze_panes = "C2"
        wb.save(out / f"stage1_part{k + 1}.xlsx")
    print(f"{len(tickers)} companies -> {N_FILES} files of up to {size} rows, {len(head) - 2} formulas per row")


if __name__ == "__main__":
    main()
