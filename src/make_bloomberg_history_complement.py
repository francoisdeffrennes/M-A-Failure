"""Bloomberg history, stage 1 complement.
The original-reported override (FILING_STATUS=OR) returns no cash-paid-for-acquisitions before fiscal 2009, and the
GICS sector is missing for most delisted companies. This file downloads, for the same companies:
  - INDUSTRY_SECTOR (Bloomberg sector, available for delisted companies) to exclude financials;
  - CF_CASH_FOR_ACQUIS_SUBSIDIARIES for fiscal 2001-2012 WITHOUT the override (standardised values);
    2010-2012 overlap with the original-reported series and measure the difference.
Output: outputs/bloomberg_history/complement_partN.xlsx
"""
from pathlib import Path
import openpyxl
from openpyxl.styles import Font
from make_bloomberg_history import universe, ROOT

YEARS = range(2001, 2013)
N_FILES = 2


def main():
    tickers = universe()
    out = ROOT / "outputs/bloomberg_history"
    size = -(-len(tickers) // N_FILES)
    for k in range(N_FILES):
        part = tickers[k * size:(k + 1) * size]
        wb = openpyxl.Workbook()
        rd = wb.active
        rd.title = "LISEZ-MOI"
        for line in [f"COMPLÉMENT - fichier {k + 1} sur {N_FILES} ({len(part)} entreprises)",
                     "Même procédure : ouvrir, onglet 'data', attendre qu'AUCUNE cellule n'affiche '#N/A Requesting Data...',",
                     "puis Ctrl+A, Copier, Collage spécial > Valeurs, enregistrer, envoyer."]:
            rd.append([line])
        ws = wb.create_sheet("data")
        ws.append(["bloomberg_ticker", "industry_sector"] + [f"cash_acq_std_{y}" for y in YEARS])
        for c in ws[1]:
            c.font = Font(bold=True)
        for i, (base, _) in enumerate(part, start=2):
            t = f"{base} Equity" if " " in base else f"{base} US Equity"
            ws.append([t, f'=BDP($A{i},"INDUSTRY_SECTOR")'] +
                      [f'=BDP($A{i},"CF_CASH_FOR_ACQUIS_SUBSIDIARIES","EQY_FUND_YEAR",{y},"FUND_PER","Y")' for y in YEARS])
        ws.freeze_panes = "B2"
        wb.save(out / f"complement_part{k + 1}.xlsx")
    print(len(tickers), "companies")


if __name__ == "__main__":
    main()
