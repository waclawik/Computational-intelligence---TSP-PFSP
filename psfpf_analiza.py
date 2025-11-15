import pandas as pd
from pathlib import Path
import xlsxwriter

base = Path("/content")  
src = base / "wyniki_pfsp_tabu.csv"  

# wczytaj CSV z autodetekcją separatora
df = pd.read_csv(src, sep=None, engine="python")
df.columns = [c.strip().lower() for c in df.columns]
df = df.rename(columns={
    'zestaw':'dataset',
    'bestmakespan':'bestdistance',
    'avgmakespan':'avgdistance'
})
for c in ['iterations','noimprove','tabubase']:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors='coerce')
df['movetype'] = df['movetype'].astype(str).str.strip()
df['dataset']  = df['dataset'].astype(str).str.strip()

def summarize_param(dfi, param_col):
    grp = dfi.groupby(param_col, as_index=False).agg(
        min_bestdistance=('bestdistance','min'),
        mean_bestdistance=('bestdistance','mean'),
        sd_bestdistance=('bestdistance','std'),
        mean_avgdistance=('avgdistance','mean'),
        sd_avgdistance=('avgdistance','std'),
        n=('bestdistance','count')
    )
    try:
        grp[param_col] = pd.to_numeric(grp[param_col])
        grp = grp.sort_values(param_col)
    except Exception:
        grp = grp.sort_values(param_col)
    return grp


summaries = {}
for ds, dfi in df.groupby('dataset'):
    for param in ['iterations','noimprove','tabubase','movetype']:
        summaries[(ds,param)] = summarize_param(dfi, param)


excel_path = base / "PFSP_Tabu_param_analysis.xlsx"
wb = xlsxwriter.Workbook(str(excel_path))

def write_sheet_with_charts(wb, sheet_name, sdf, param_name):
    ws = wb.add_worksheet(sheet_name[:31])

    for j, col in enumerate(sdf.columns):
        ws.write(0, j, col)
        for i, val in enumerate(sdf[col], start=1):
            ws.write(i, j, val)
    cols = {c:j for j,c in enumerate(sdf.columns)}
    nrows = len(sdf)+1

    for metric, title in [('mean_bestdistance','Mean Best Distance'),
                          ('min_bestdistance','Min Best Distance'),
                          ('mean_avgdistance','Mean Avg Distance')]:
        ch = wb.add_chart({'type':'line'})
        ch.add_series({
            'name': title,
            'categories': [sheet_name[:31], 1, cols[param_name], nrows-1, cols[param_name]],
            'values':     [sheet_name[:31], 1, cols[metric],    nrows-1, cols[metric]],
            'marker': {'type':'automatic'}
        })
        ch.set_title({'name': f'{sheet_name}: {title} vs {param_name}'})
        ch.set_x_axis({'name': param_name})
        ch.set_y_axis({'name': metric})
        ws.insert_chart(1, len(sdf.columns)+2, ch, {'x_scale':1.05,'y_scale':1.05})

# index
index_ws = wb.add_worksheet("INDEX")
index_ws.write(0,0,"Sheets")
r = 1
for (ds,param), sdf in summaries.items():
    name = f"{ds}_{param}"
    write_sheet_with_charts(wb, name, sdf, param)
    index_ws.write(r,0,name); r += 1
wb.close()

best_rows = df.sort_values('bestdistance').groupby('dataset').head(1).reset_index(drop=True)
best_csv = base / "PFSP_Tabu_best_configs.csv"
best_rows.to_csv(best_csv, index=False)

print("Zapisano:", excel_path)
print("Zapisano:", best_csv)
